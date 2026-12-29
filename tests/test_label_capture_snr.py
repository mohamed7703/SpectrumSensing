"""Tests for per-frame SNR labelling of the 915 MHz tone captures."""

import csv

import numpy as np
import pytest

from scripts.label_capture_snr import FRAME, TONE_CYCLES, label_folder, measure_frames


def _noise(rng: np.random.Generator, frames: int, power: float = 1e-7) -> np.ndarray:
    n = frames * FRAME
    return np.sqrt(power / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


def _tone(frames: int, power: float, cycles: float = TONE_CYCLES) -> np.ndarray:
    return np.sqrt(power) * np.exp(2j * np.pi * cycles * np.arange(frames * FRAME))


@pytest.mark.parametrize("snr_db", [-12.0, 0.0, 20.0, 40.0])
@pytest.mark.parametrize("cycles", [TONE_CYCLES - 1.2e-4, TONE_CYCLES, TONE_CYCLES + 1.2e-4])
def test_known_snr_is_recovered_across_observed_frequency_range(snr_db: float, cycles: float) -> None:
    iq = _noise(np.random.default_rng(1), 400) + _tone(400, 1e-7 * 10 ** (snr_db / 10), cycles)
    _, _, snr = measure_frames(iq)
    assert np.isfinite(snr).mean() > 0.95
    assert np.nanmedian(snr) == pytest.approx(snr_db, abs=0.3)


def test_noise_only_frames_get_no_snr() -> None:
    _, noise, snr = measure_frames(_noise(np.random.default_rng(2), 2000))
    assert np.isfinite(snr).sum() <= 2
    assert np.median(noise) == pytest.approx(-70.0, abs=0.1)


def test_level_change_inside_a_recording_is_followed() -> None:
    iq = _noise(np.random.default_rng(3), 200)
    iq = iq + np.concatenate([_tone(100, 1e-6), _tone(100, 1e-8)])
    snr = measure_frames(iq)[2]
    assert np.nanmedian(snr[:100]) == pytest.approx(10, abs=0.3)
    assert np.nanmedian(snr[100:]) == pytest.approx(-10, abs=0.5)


def test_folder_labels_flag_interference_and_never_overwrite(tmp_path) -> None:
    rng, root = np.random.default_rng(4), tmp_path / "captures"
    root.mkdir()
    burst = _noise(rng, 10) + np.concatenate([np.zeros(5 * FRAME), _noise(rng, 5, 4e-7)])
    _noise(rng, 10).astype("<c8").tofile(root / "noise_915MHz_g30_r1.cfile")
    (burst + _tone(10, 1e-6)).astype("<c8").tofile(root / "sig_915MHz_g30_gen-33dBm_r2.cfile")
    out = tmp_path / "labels.csv"
    assert label_folder(tmp_path, out) == 20
    with out.open(newline="") as f:
        rows = list(csv.DictReader(f))
    sig = [r for r in rows if r["label"] == "1"]
    assert [r["interference"] for r in sig] == ["0"] * 5 + ["1"] * 5
    assert sig[0]["gen_dbm"] == "-33" and sig[0]["rep"] == "2"
    assert all(r["snr_db"] == "" for r in rows if r["label"] == "0")
    with pytest.raises(FileExistsError):
        label_folder(tmp_path, out)
