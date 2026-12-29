"""Tests for the recipe that puts RadioML signals inside our own empty air."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_sensing_dataset import FRAME, STEPS, add_to_air, build, make_signals
from scripts.check_sensing_dataset import (ai_features, check_labels, check_reuse, focused_score, load_labels,
                                           spectrum)

COUNTS = {"learn": 4, "tune": 2, "line": 2, "exam": 2}
STRENGTHS = [-20, 0]
KINDS = ["OOK", "FM", "QPSK"]


def _air_steps(rng: np.random.Generator, slices: int) -> np.ndarray:
    return np.round(rng.normal(0.4, 1.86, (slices, FRAME, 2)))


def _save_iq(path: Path, steps: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    (steps.reshape(-1) / STEPS).astype("<f4").tofile(path)


@pytest.fixture
def config(tmp_path: Path) -> dict:
    """A tiny version of every input, laid out like the real ones."""
    rng = np.random.default_rng(0)
    _save_iq(tmp_path / "air.iq", _air_steps(rng, 130))
    per_kind = len(STRENGTHS) * sum(COUNTS.values())
    rows = [(k, snr, 1000 * n + 100 * (snr == 30) + i) for n, k in enumerate(KINDS) for snr in (28, 30)
            for i in range(per_kind // 2)]
    signals = tmp_path / "radioml"
    signals.mkdir()
    np.save(signals / "radioml_clean_iq.npy", rng.integers(-32767, 32768, (len(rows), FRAME, 2)).astype(np.int16))
    with (signals / "radioml_clean_labels.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "kind", "snr_db", "source_row", "peak"])
        writer.writerows([i, *row, 1.0] for i, row in enumerate(rows))
    captures, sheet = tmp_path / "sweep", []
    for name, label in (("noise_r1.cfile", 0), ("sig_a.cfile", 1), ("sig_b.cfile", 1), ("sig_fade.cfile", 1)):
        _save_iq(captures / "captures" / name, _air_steps(rng, 40))
        for i in range(40):
            level = -60 + 0.05 * i
            sheet.append(["captures", name, "", 1, i, label, level if label else "", -70,
                          (-12 if name == "sig_a.cfile" else 3) if label else "", int(label and i == 7)])
    with (tmp_path / "frame_snr.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow("folder file gen_dbm rep frame label tone_dbfs noise_dbfs snr_db interference".split())
        writer.writerows(sheet)
    return {
        "name": "tiny", "seed": 5,
        "air": {"path": str(tmp_path / "air.iq"), "first_slice": 1, "gap_slices": 2},
        "signals": {"folder": str(signals), "snr_db": STRENGTHS, "per_kind_and_strength": COUNTS, "max_shift": 0.375},
        "fades": {"labels": str(tmp_path / "frame_snr.csv"), "files": ["captures/sig_fade.cfile"], "span": 16},
        "final": {"captures": str(captures), "labels": str(tmp_path / "frame_snr.csv"),
                  "snr_edges_db": [-15, -10, 5], "per_group": 10},
    }


def _labels(folder: Path) -> list[dict]:
    return list(csv.DictReader((folder / "labels.csv").open(encoding="utf8")))


def test_air_without_a_signal_comes_back_unchanged() -> None:
    air = _air_steps(np.random.default_rng(1), 50)
    np.testing.assert_array_equal(add_to_air(air, np.zeros_like(air), np.random.default_rng(2)), air)


@pytest.mark.parametrize("snr_db", [-20, -10, 0])
def test_adding_a_signal_adds_only_the_signals_own_power(snr_db: int) -> None:
    rng = np.random.default_rng(3)
    air = _air_steps(rng, 3000)
    air_power = (air**2).sum(axis=2).mean(axis=1)
    signal = rng.normal(0, 1, air.shape) * np.sqrt(air_power * 10 ** (snr_db / 10) / 2)[:, None, None]
    mixed = add_to_air(air, signal, rng)
    extra = (mixed**2 - air**2 - signal**2 - 2 * air * signal).sum(axis=2).mean() / air_power.mean()
    assert abs(extra) < 0.004  # plain dithered rounding adds 0.034 to 0.048


def test_build_is_balanced_and_uses_nothing_twice(tmp_path: Path, config: dict) -> None:
    build(config, tmp_path / "out")
    rows = [r for r in _labels(tmp_path / "out") if r["part"] != "final"]
    for part, count in COUNTS.items():
        busy = [r for r in rows if r["part"] == part and r["busy"] == "1"]
        assert len(busy) * 2 == sum(r["part"] == part for r in rows) == len(np.load(tmp_path / "out" / f"iq_{part}.npy"))
        cells = [(r["kind"], int(r["snr_db"])) for r in busy]
        assert all(cells.count((k, s)) == count for k in KINDS for s in STRENGTHS)
    air = [int(r["air_slice"]) for r in rows]
    used = [r["radioml_row"] for r in rows if r["busy"] == "1"]
    assert len(set(air)) == len(air) and min(air) == 1
    assert len(set(used)) == len(used)
    ends = [[int(r["air_slice"]) for r in rows if r["part"] == p] for p in COUNTS]
    assert [min(b) - max(a) - 1 for a, b in zip(ends, ends[1:])] == [2, 2, 2]


def test_free_slices_are_untouched_and_busy_ones_hold_the_labelled_signal(tmp_path: Path, config: dict) -> None:
    build(config, tmp_path / "out")
    air = np.round(np.fromfile(config["air"]["path"], "<f4").astype(float) * STEPS).reshape(-1, FRAME, 2)
    radioml = np.load(Path(config["signals"]["folder"]) / "radioml_clean_iq.npy")
    for part in COUNTS:
        iq = np.load(tmp_path / "out" / f"iq_{part}.npy")
        for r in (r for r in _labels(tmp_path / "out") if r["part"] == part):
            mine, original = iq[int(r["row"])], air[int(r["air_slice"])]
            if r["busy"] == "0":
                np.testing.assert_array_equal(mine, original)
                continue
            signal = make_signals(radioml[[int(r["radioml_row"])]], np.array([float(r["shift"])]),
                                  np.array([float(r["fade_db"])]))[0]
            gain = (signal * (mine - original)).sum() / (signal**2).sum()
            strength = 20 * np.log10(gain) - 10 * np.log10((original**2).sum(axis=1).mean())
            assert strength == pytest.approx(int(r["snr_db"]), abs=2.0 if r["snr_db"] == "-20" else 0.3)


def test_final_exam_leaves_out_interference_and_the_fade_recordings(tmp_path: Path, config: dict) -> None:
    build(config, tmp_path / "out")
    rows = [r for r in _labels(tmp_path / "out") if r["part"] == "final"]
    busy = [r for r in rows if r["busy"] == "1"]
    assert len(rows) - len(busy) == 40 and len(busy) == 20
    assert {r["air_file"] for r in busy} == {"captures/sig_a.cfile", "captures/sig_b.cfile"}
    assert not any(r["air_slice"] == "7" for r in busy)
    capture = np.fromfile(Path(config["final"]["captures"]) / busy[0]["air_file"], "<f4").reshape(-1, FRAME, 2)
    np.testing.assert_array_equal(np.load(tmp_path / "out" / "iq_final.npy")[int(busy[0]["row"])],
                                  np.round(capture[int(busy[0]["air_slice"])].astype(float) * STEPS))


def test_same_recipe_gives_the_same_files_and_never_overwrites(tmp_path: Path, config: dict) -> None:
    build(config, tmp_path / "a")
    build(config, tmp_path / "b")
    first, second = (json.loads((tmp_path / n / "manifest.json").read_text(encoding="utf8")) for n in "ab")
    assert first == second and set(first["files"]) == {"labels.csv", *(f"iq_{p}.npy" for p in (*COUNTS, "final"))}
    with pytest.raises(FileExistsError):
        build(config, tmp_path / "a")


def test_label_check_passes_good_labels_and_catches_wrong_ones(tmp_path: Path, config: dict) -> None:
    build(config, tmp_path / "out")
    labels = load_labels(tmp_path / "out")
    assert check_reuse(tmp_path / "out", labels) == {"slices": 180, "repeated_slices": 0, "repeated_air": 0, "repeated_radioml": 0}
    assert abs(check_labels(tmp_path / "out", config, labels["learn"], "learn")["0"]["typical_error_db"]) < 0.1
    swapped = {**labels["learn"], "radioml_row": labels["learn"]["radioml_row"][::-1]}
    swapped["radioml_row"] = np.where(labels["learn"]["busy"], np.nan_to_num(swapped["radioml_row"], nan=0), np.nan)
    assert check_labels(tmp_path / "out", config, swapped, "learn")["0"]["within_db_95"] > 5


def test_ai_features_ignore_volume_and_focused_score_finds_a_told_signal() -> None:
    rng = np.random.default_rng(4)
    air = _air_steps(rng, 200)
    np.testing.assert_allclose(ai_features(air * 3), ai_features(air), atol=1e-3)
    time = 2 * np.pi * 0.2 * np.arange(FRAME)
    tone = np.stack([np.cos(time), np.sin(time)], axis=1) * np.sqrt((air**2).sum(axis=2).mean() * 0.1)
    background, place, width = spectrum(air).mean(axis=0), np.full(200, 0.2), np.full(200, 0.002)
    empty = focused_score(spectrum(air), background, place, width)
    assert (focused_score(spectrum(air + tone), background, place, width) > empty.max()).mean() > 0.95
