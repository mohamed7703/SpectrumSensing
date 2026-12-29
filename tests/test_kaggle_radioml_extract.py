"""Runs the Kaggle extraction notebook, and its local twin, on a small made-up file with RadioML's layout."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib
import numpy as np
import pytest

from scripts.extract_radioml_clean import extract
from src.training.dataset_loader import MODULATION_CLASSES

matplotlib.use("Agg")
NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "kaggle_radioml_extract.ipynb"
BLOCK, KEEP = 16, 16  # frames per kind and strength in the made-up file; frames kept per kind


def _write_source(path: Path, swap_kinds: bool = False) -> None:
    """Write only the +28 and +30 dB blocks; every other row stays zero."""
    rng = np.random.default_rng(0)
    rows = 24 * 26 * BLOCK
    with h5py.File(path, "w") as f:
        x = f.create_dataset("X", (rows, 1024, 2), "f4", chunks=(BLOCK, 1024, 2))
        y = f.create_dataset("Y", (rows, 24), "i8")
        z = f.create_dataset("Z", (rows, 1), "i8")
        for kind in range(24):
            for level in (24, 25):
                start = (kind * 26 + level) * BLOCK
                block = rng.standard_normal((BLOCK, 1024, 2)) * rng.uniform(0.01, 5, (BLOCK, 1, 1))
                block[3] = 0  # an empty frame
                block[5] = block[4]  # a repeated frame
                x[start:start + BLOCK] = block
                y[start:start + BLOCK, (kind + swap_kinds) % 24] = 1
                z[start:start + BLOCK] = -20 + 2 * level


def _run(tmp_path: Path) -> dict:
    """Execute the notebook's code cells with Kaggle's folders pointed at tmp_path."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    for old, new in (("/kaggle/input", (tmp_path / "in").as_posix()),
                     ("/kaggle/working", (tmp_path / "out").as_posix()),
                     ("KEEP_PER_KIND = 4704", f"KEEP_PER_KIND = {KEEP}")):
        assert code.count(old) == 1, old
        code = code.replace(old, new)
    (tmp_path / "out").mkdir()
    space: dict = {}
    exec(compile(code, str(NOTEBOOK), "exec"), space)
    return space


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "in" / "datasets" / "someone" / "radioml2018"
    folder.mkdir(parents=True)
    return folder / "GOLD_XYZ_OSC.0001_1024.hdf5"


def test_extract_matches_source_and_skips_empty_or_repeated_frames(tmp_path: Path, source: Path) -> None:
    _write_source(source)
    space = _run(tmp_path)
    out = tmp_path / "out"
    iq = np.load(out / "radioml_clean_iq.npy")
    labels = list(csv.DictReader((out / "radioml_clean_labels.csv").open(encoding="utf8")))
    rows = np.array([int(r["source_row"]) for r in labels])
    peak = np.array([float(r["peak"]) for r in labels])
    assert iq.dtype == np.int16 and iq.shape == (24 * KEEP, 1024, 2) and len(labels) == len(iq)
    assert len(np.unique(rows)) == len(rows)
    assert not np.isin(rows % BLOCK, (3, 5)).any()
    with h5py.File(source) as f:
        x, y, z = (f[name][:] for name in "XYZ")
    assert np.abs(iq / 32767 * peak[:, None, None] - x[rows]).max() <= peak.max() / 32767
    assert [r["kind"] for r in labels] == [MODULATION_CLASSES[k] for k in y[rows].argmax(axis=1)]
    assert [int(r["snr_db"]) for r in labels] == z[rows, 0].tolist()
    about = json.loads((out / "radioml_clean_about.json").read_text(encoding="utf8"))
    assert about["frames"] == len(iq) and about["skipped_empty_or_repeated"] == 24 * 2 * 2
    assert "CC BY-NC-SA 4.0" in about["licence"]
    assert (out / "radioml_clean_picture.png").stat().st_size > 10_000
    assert space["KINDS"] == list(MODULATION_CLASSES)


def test_damaged_copy_fails_the_check(tmp_path: Path, source: Path) -> None:
    _write_source(source)
    space = _run(tmp_path)
    cells = json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]
    check = next("".join(c["source"]) for c in cells if "All checks passed" in "".join(c["source"])
                 and c["cell_type"] == "code")
    exec(check, space)  # an undamaged copy passes when the cell is run again on its own
    space["iq"][KEEP + 1, 100, 0] ^= 0x0FFF
    space["iq"].flush()
    with pytest.raises(ValueError, match="doesn't match the original"):
        exec(check, space)


def test_file_in_another_order_is_refused(tmp_path: Path, source: Path) -> None:
    _write_source(source, swap_kinds=True)
    with pytest.raises(ValueError, match="not in the expected order"):
        _run(tmp_path)


def _fake_kagglehub(monkeypatch: pytest.MonkeyPatch, attach) -> list[str]:
    """Stand in for Kaggle's library, so no test can reach the real dataset."""
    calls: list[str] = []

    def dataset_download(handle: str) -> str:
        calls.append(handle)
        return attach()

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_download=dataset_download))
    return calls


def test_on_kaggle_the_dataset_is_attached_automatically(
        tmp_path: Path, source: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def attach() -> str:
        _write_source(source)
        return str(source.parent)

    calls = _fake_kagglehub(monkeypatch, attach)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    _run(tmp_path)
    assert calls == ["pinxau1000/radioml2018"]
    assert (tmp_path / "out" / "radioml_clean_about.json").exists()


def test_failed_attach_says_why_and_lists_what_is_there(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def attach() -> str:
        raise ConnectionError("no route to Kaggle")

    (tmp_path / "in" / "some-notebook").mkdir(parents=True)
    _fake_kagglehub(monkeypatch, attach)
    monkeypatch.setenv("KAGGLE_KERNEL_RUN_TYPE", "Interactive")
    with pytest.raises(FileNotFoundError, match="some-notebook.*no route to Kaggle"):
        _run(tmp_path)


def test_off_kaggle_nothing_is_ever_downloaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "in").mkdir()
    calls = _fake_kagglehub(monkeypatch, lambda: str(tmp_path))
    monkeypatch.delenv("KAGGLE_KERNEL_RUN_TYPE", raising=False)
    with pytest.raises(FileNotFoundError, match="Add Input"):
        _run(tmp_path)
    assert calls == []


def test_local_script_makes_the_same_files_as_the_notebook(tmp_path: Path, source: Path) -> None:
    _write_source(source)
    _run(tmp_path)
    extract(source, tmp_path / "local", KEEP)
    for name in ("radioml_clean_iq.npy", "radioml_clean_labels.csv", "radioml_clean_about.json"):
        assert (tmp_path / "local" / name).read_bytes() == (tmp_path / "out" / name).read_bytes(), name
    with pytest.raises(FileExistsError):
        extract(source, tmp_path / "local", KEEP)


def test_local_script_refuses_a_file_in_another_order(tmp_path: Path, source: Path) -> None:
    _write_source(source, swap_kinds=True)
    with pytest.raises(ValueError, match="not in the expected order"):
        extract(source, tmp_path / "local", KEEP)
