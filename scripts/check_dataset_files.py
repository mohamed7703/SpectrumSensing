"""Show which data files are in place on this computer, and what to do next.

Every file is compared with the size and fingerprint of the original in
results/sensing_dataset_v1/expected_files.json. Nothing is changed unless --copy-from is given.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

EXPECTED = Path("results/sensing_dataset_v1/expected_files.json")
STEPS = {  # group: (title, what to do when it isn't ready)
    "recordings": ("59 December recordings",
                   "python -m scripts.check_dataset_files --copy-from <folder with the recordings>"),
    "long_recording": ("Long empty-air recording",
                       "python -m scripts.check_dataset_files --copy-from <folder with ampient_turned_off.iq>"),
    "radioml": ("Clean RadioML signals",
                "python -m scripts.extract_radioml_clean --source <your GOLD_XYZ_OSC.0001_1024.hdf5>"),
    "slice_labels": ("Labels for the recordings",
                     "python -m scripts.label_capture_snr --captures data/raw/2026-12-05_915MHz_sweep "
                     "--output data/processed/2026-12-05_915MHz_sweep/frame_snr.csv"),
    "dataset": ("The finished dataset",
                "python -m scripts.build_sensing_dataset --output data/processed/sensing_dataset_v1"),
}
RAW = ("recordings", "long_recording")  # copied, never made here, so they must be identical
BAD = ("missing", "wrong")


def fingerprint(path: Path) -> tuple[str, int]:
    """Return a file's SHA-256 and its number of lines.

    Args:
        path: File to read.
    """
    digest, lines = hashlib.sha256(), 0
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
            lines += block.count(b"\n")
    return digest.hexdigest(), lines


def check_file(path: Path, expected: dict, raw: bool) -> str:
    """Compare one file with the original.

    Files made on this computer may differ in a few last digits, so those only need the same shape.

    Args:
        path: File to check.
        expected: Its original ``bytes`` and ``sha256``, and ``lines`` for a .csv.
        raw: Whether the file is an original recording, which must be identical.

    Returns:
        ``same``, ``close``, ``missing`` or ``wrong``.
    """
    if not path.is_file():
        return "missing"
    if path.stat().st_size != expected["bytes"] and (raw or "lines" not in expected):
        return "wrong"
    digest, lines = fingerprint(path)
    if digest == expected["sha256"]:
        return "same"
    return "close" if not raw and lines == expected.get("lines", lines) else "wrong"


def check_all(root: Path, expected: dict) -> dict[str, dict[str, str]]:
    """Check every file of every group.

    Args:
        root: Project folder.
        expected: Contents of ``expected_files.json``.

    Returns:
        For each group, the state of each file from ``check_file``.
    """
    return {group: {name: check_file(root / name, facts, group in RAW) for name, facts in files.items()}
            for group, files in expected.items()}


def report(states: dict[str, dict[str, str]]) -> list[str]:
    """Describe the state of every group and the next step.

    Args:
        states: Result of ``check_all``.
    """
    lines, next_step = [], None
    for number, (group, files) in enumerate(states.items(), 1):
        title, action = STEPS[group]
        bad = {name: state for name, state in files.items() if state in BAD}
        if not bad:
            same = set(files.values()) == {"same"}
            lines.append(f"{number}. {title:<26} ready" + (", identical to ours" if same else ", slightly different from ours"))
            continue
        next_step = next_step or action
        lines.append(f"{number}. {title:<26} {len(files) - len(bad)} of {len(files)} files ready")
        if len(bad) < len(files) or "wrong" in bad.values():
            lines += [f"     {state}: {name}" for name, state in list(bad.items())[:5]]
    if any(state in BAD for state in states["dataset"].values()):
        return [*lines, "", "Next:", f"  {next_step}"]
    return [*lines, "", "The dataset is ready. Next:", "  python -m scripts.train_sensing_cnn --quick"]


def copy_from(source: Path, root: Path, expected: dict) -> list[str]:
    """Find the original recordings anywhere in a folder and copy them to the right places.

    Some recordings share a name but hold different data, so files are matched by content.

    Args:
        source: Folder to search, including its subfolders.
        root: Project folder.
        expected: Contents of ``expected_files.json``.

    Returns:
        Names of the files that were copied.
    """
    wanted = {facts["sha256"]: name for group in RAW for name, facts in expected[group].items()
              if not (root / name).exists()}
    sizes = {facts["bytes"] for group in RAW for facts in expected[group].values()}
    copied = []
    for path in sorted(p for p in source.rglob("*") if p.is_file() and p.stat().st_size in sizes):
        name = wanted.pop(fingerprint(path)[0], None)
        if name:
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, root / name)
            copied.append(name)
    return copied


def main() -> None:
    """Check, and optionally copy, from the command line. Run from the project folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy-from", type=Path,
                        help="find the original recordings in this folder and copy them into place")
    args = parser.parse_args()
    expected, root = json.loads(EXPECTED.read_text(encoding="utf8")), Path()
    if args.copy_from:
        if not args.copy_from.is_dir():
            parser.error(f"no folder at {args.copy_from}")
        print(f"Copied {len(copy_from(args.copy_from, root, expected))} recordings into data/raw\n", flush=True)
    print("Checking the files. This can take a minute.\n", flush=True)
    print("\n".join(report(check_all(root, expected))))


if __name__ == "__main__":
    main()
