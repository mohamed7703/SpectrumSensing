"""Tests for training the project's network on our dataset and scoring it on the exams."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.build_sensing_dataset import FIELDS, FRAME
from scripts.check_sensing_dataset import load_labels
from scripts.score_sensing_cnn import final_exam, first_exam, score, set_line, table
from scripts.train_sensing_cnn import load_part, prepare, train

CONFIG = {"model": "gap", "seed": 1, "epochs": 3, "patience": 3, "min_delta": 0.0, "batch_size": 16,
          "learning_rate": {"gap": 0.03, "batchnorm": 0.01, "baseline": 0.01},
          "optimizer": {"name": "SGD", "momentum": 0.9, "weight_decay": 0.0001},
          "quick": {"learn": 32, "tune": 16, "epochs": 2}}


def _make_part(folder: Path, part: str, slices: int, rng: np.random.Generator) -> list[tuple]:
    """Write noise slices, every second one with a strong tone, and return their label rows."""
    time, iq = np.arange(FRAME), rng.normal(0, 20, (slices, FRAME, 2))
    rows = []
    for i in range(slices):
        busy = i % 2
        if busy:
            iq[i] += 60 * np.stack([np.cos(1.5 * time), np.sin(1.5 * time)], axis=1)
        rows.append((part, i, busy, "tone" if busy else "", 6 if busy else "", "", "", f"take{i % 3}", i, ""))
    np.save(folder / f"iq_{part}.npy", np.round(iq).astype(np.int16))
    return rows


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """A tiny dataset laid out like the real one."""
    folder, rng = tmp_path / "dataset", np.random.default_rng(0)
    folder.mkdir()
    rows = [row for part, n in (("learn", 64), ("tune", 32), ("line", 32), ("exam", 32), ("final", 48))
            for row in _make_part(folder, part, n, rng)]
    with (folder / "labels.csv").open("w", newline="", encoding="utf8") as handle:
        csv.writer(handle).writerows([FIELDS, *rows])
    (folder / "manifest.json").write_text(json.dumps({"recipe": {"final": {"snr_edges_db": [5, 10]}}}), encoding="utf8")
    return folder


def test_prepare_removes_offset_and_volume_without_overflow() -> None:
    rng = np.random.default_rng(1)
    quiet = rng.integers(-50, 50, (3, FRAME, 2)).astype(np.int16)
    loud = (quiet.astype(int) * 500 + 7000).astype(np.int16)
    np.testing.assert_allclose(prepare(loud), prepare(quiet), atol=1e-4)
    np.testing.assert_allclose((prepare(loud) ** 2).mean(axis=(1, 2)), 1, rtol=1e-4)
    assert prepare(loud).dtype == np.float32


def test_a_sample_is_half_busy_and_keeps_its_labels(dataset: Path) -> None:
    busy = load_labels(dataset)["learn"]["busy"]
    x, y = load_part(dataset, "learn", busy, 20, seed=3)
    assert x.shape == (20, FRAME, 2) and y.sum() == 10
    peak = np.abs(np.fft.fft(x[..., 0] + 1j * x[..., 1], axis=1)).max(axis=1)
    np.testing.assert_array_equal(peak > 0.5 * FRAME, y == 1)


def test_first_exam_counts_hits_by_strength() -> None:
    labels = {"busy": np.array([False, False, True, True, True, True]), "snr_db": np.array([np.nan, np.nan, -10, -10, 0, 0]),
              "kind": np.array(["", "", "FM", "OOK", "FM", "OOK"])}
    result = first_exam(np.array([0.1, 0.9, 0.2, 0.8, 0.8, 0.9]), labels, 0.5)
    assert result == {"false_alarms": 0.5, "caught": {"-10": 0.5, "0": 1.0},
                      "caught_by_kind_at_-10": {"FM": 0.0, "OOK": 1.0}}


def test_final_exam_sets_its_own_line_and_leaves_each_empty_recording_out() -> None:
    rng = np.random.default_rng(2)
    empty = rng.uniform(0.5, 0.6, 3000)
    labels = {"busy": np.repeat([False, True], [3000, 100]), "snr_db": np.r_[np.full(3000, np.nan), np.full(100, -12.0)],
              "air_file": np.array([f"take{i % 3}" for i in range(3000)] + ["sig"] * 100)}
    result = final_exam(np.r_[empty, np.full(100, 0.7)], labels, [-15, -10], old_line=0.4)
    assert result["caught"] == {"-15 to -10": 1.0} and result["false_alarms_if_line_not_reset"] == 1.0
    assert len(result["false_alarms"]) == 3 and max(result["false_alarms"]) < 0.03
    assert np.mean(empty > set_line(empty)) == pytest.approx(0.01, abs=0.001)


def test_table_shows_every_detector() -> None:
    facts = {"false_alarms": [0.01, 0.02], "caught": {"-15 to -10": 0.93}}
    text = table({"ai": facts, "cnn": facts}, "FINAL")
    assert "Small AI" in text and "This network" in text and "93%" in text and "1.0% to 2.0%" in text


def test_training_never_needs_the_exams_and_scoring_finds_an_easy_signal(dataset: Path, tmp_path: Path) -> None:
    pytest.importorskip("tensorflow")
    kept = {part: (dataset / f"iq_{part}.npy").read_bytes() for part in ("line", "exam", "final")}
    for part in kept:
        (dataset / f"iq_{part}.npy").unlink()
    run = tmp_path / "run"
    summary = train({**CONFIG, "dataset": str(dataset), "epochs": 8, "patience": 8}, run)
    assert summary["learn_slices"] == 64 and summary["tune_slices"] == 32
    epochs = list(csv.DictReader((run / "progress.csv").open(encoding="utf8")))
    assert [int(e["epoch"]) for e in epochs] == list(range(1, 9))
    for part, data in kept.items():
        (dataset / f"iq_{part}.npy").write_bytes(data)
    result = score(run, dataset)
    assert result == json.loads((run / "scores.json").read_text(encoding="utf8"))
    assert result["first_exam"]["caught"]["6"] > 0.9 and result["final_exam"]["caught"]["5 to 10"] > 0.9


@pytest.mark.parametrize("model", ["batchnorm", "baseline"])
def test_quick_runs_work_for_the_other_networks(dataset: Path, tmp_path: Path, model: str) -> None:
    pytest.importorskip("tensorflow")
    summary = train({**CONFIG, "dataset": str(dataset), "model": model}, tmp_path / "run", quick=True)
    assert summary["learn_slices"] == 32 and summary["epochs_run"] == 2 and (tmp_path / "run" / "best.keras").is_file()
    with pytest.raises(FileExistsError):
        train({**CONFIG, "dataset": str(dataset), "model": model}, tmp_path / "run", quick=True)
