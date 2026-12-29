"""Tests for the script that says which data files are in place."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.check_dataset_files import EXPECTED, STEPS, check_all, copy_from, report

FILES = {
    "recordings": {"data/raw/captures/r1.cfile": b"first take", "data/raw/repeats/r1.cfile": b"other take"},
    "long_recording": {"data/raw/air.iq": b"a long recording"},
    "radioml": {"data/raw/clean.npy": b"clean signals"},
    "slice_labels": {"data/processed/labels.csv": b"a,b\n1,2\n"},
    "dataset": {"data/processed/iq_learn.npy": b"slices", "data/processed/dataset_labels.csv": b"x\n"},
}


@pytest.fixture
def expected() -> dict:
    """The made-up files above, described the way the real list describes ours."""
    return {group: {name: {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                           **({"lines": data.count(b"\n")} if ".csv" in name else {})} for name, data in files.items()}
            for group, files in FILES.items()}


def _write(root: Path, *groups: str) -> None:
    for group in groups:
        for name, data in FILES[group].items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)


def test_an_empty_folder_starts_with_the_recordings(tmp_path: Path, expected: dict) -> None:
    assert report(check_all(tmp_path, expected))[-1].strip() == STEPS["recordings"][1]


def test_the_next_step_is_the_first_one_that_isnt_ready(tmp_path: Path, expected: dict) -> None:
    _write(tmp_path, "recordings", "long_recording")
    assert "extract_radioml_clean" in report(check_all(tmp_path, expected))[-1]


def test_a_copied_dataset_is_enough_to_train(tmp_path: Path, expected: dict) -> None:
    _write(tmp_path, "dataset")
    assert "train_sensing_cnn" in report(check_all(tmp_path, expected))[-1]


def test_changed_recordings_are_wrong_but_rebuilt_files_may_differ_slightly(tmp_path: Path, expected: dict) -> None:
    _write(tmp_path, *FILES)
    (tmp_path / "data/raw/air.iq").write_bytes(b"a l0ng recording")
    (tmp_path / "data/processed/iq_learn.npy").write_bytes(b"slicez")
    (tmp_path / "data/processed/labels.csv").write_bytes(b"a,b\n1,2.0\n")
    states = check_all(tmp_path, expected)
    assert states["long_recording"] == {"data/raw/air.iq": "wrong"}
    assert states["dataset"]["data/processed/iq_learn.npy"] == "close"
    assert states["slice_labels"] == {"data/processed/labels.csv": "close"}


def test_unfinished_files_are_wrong(tmp_path: Path, expected: dict) -> None:
    _write(tmp_path, *FILES)
    (tmp_path / "data/processed/iq_learn.npy").write_bytes(b"sli")
    (tmp_path / "data/processed/labels.csv").write_bytes(b"a,b\n")
    states = check_all(tmp_path, expected)
    assert states["dataset"]["data/processed/iq_learn.npy"] == "wrong"
    assert states["slice_labels"] == {"data/processed/labels.csv": "wrong"}
    assert "label_capture_snr" in report(states)[-1]


def test_recordings_with_the_same_name_are_told_apart_by_content(tmp_path: Path, expected: dict) -> None:
    drive = tmp_path / "drive"
    (drive / "captures").mkdir(parents=True)
    (drive / "r1.cfile").write_bytes(b"other take")
    (drive / "captures" / "r1.cfile").write_bytes(b"first take")
    (drive / "unrelated").write_bytes(b"0123456789")
    assert len(copy_from(drive, tmp_path / "project", expected)) == 2
    states = check_all(tmp_path / "project", expected)
    assert set(states["recordings"].values()) == {"same"}
    assert copy_from(drive, tmp_path / "project", expected) == []


def test_the_real_list_covers_every_group() -> None:
    real = json.loads((Path(__file__).parents[1] / EXPECTED).read_text(encoding="utf8"))
    assert list(real) == list(STEPS)
    assert {group: len(files) for group, files in real.items()} == {
        "recordings": 59, "long_recording": 1, "radioml": 2, "slice_labels": 1, "dataset": 6}
