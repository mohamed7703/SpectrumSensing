"""Take the cleanest signals out of a full RadioML 2018.01A file on this computer.

Makes the same files as notebooks/kaggle_radioml_extract.ipynb, for anyone who already has the full
file. It reads that file and never changes or downloads it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

KEEP_SNRS = (28, 30)  # dB: only the cleanest signals
KEEP_PER_KIND = 4704  # 16 strengths x 294 frames in our dataset, each frame used once
SEED = 2018
# The classes.txt that ships with RadioML is in the wrong order. This is the order the file really uses.
KINDS = ["OOK", "4ASK", "8ASK", "BPSK", "QPSK", "8PSK", "16PSK", "32PSK",
         "16APSK", "32APSK", "64APSK", "128APSK", "16QAM", "32QAM", "64QAM", "128QAM", "256QAM",
         "AM-SSB-WC", "AM-SSB-SC", "AM-DSB-WC", "AM-DSB-SC", "FM", "GMSK", "OQPSK"]
SNRS = list(range(-20, 31, 2))


def block_size(source: h5py.File) -> int:
    """Return the number of frames per kind and strength, or refuse a file with another layout.

    Args:
        source: Open RadioML file.
    """
    shapes = [source[name].shape for name in "XYZ"]
    total = shapes[0][0]
    block = total // (len(KINDS) * len(SNRS))
    if shapes != [(total, 1024, 2), (total, len(KINDS)), (total, 1)] or block * len(KINDS) * len(SNRS) != total:
        raise ValueError(f"this file isn't laid out like RadioML 2018.01A: {shapes}")
    return block


def usable_frames(frames: np.ndarray, peaks: np.ndarray, seen: set[bytes]) -> list[int]:
    """Return the frames that are neither empty nor a repeat, and remember them in ``seen``.

    Args:
        frames: Frames of one block, shape (frames, 1024, 2).
        peaks: Largest absolute value in each frame.
        seen: Fingerprints of every frame accepted so far.
    """
    usable = []
    for i, frame in enumerate(frames):
        mark = hashlib.blake2b(frame.tobytes(), digest_size=16).digest()
        if np.isfinite(peaks[i]) and peaks[i] > 0 and mark not in seen:
            seen.add(mark)
            usable.append(i)
    return usable


def extract(source: Path, output: Path, keep_per_kind: int = KEEP_PER_KIND) -> dict:
    """Copy the clean frames into a folder, each scaled to its peak and stored as 16-bit numbers.

    Args:
        source: The full RadioML .hdf5 file.
        output: Folder for the result; an existing extract is never overwritten.
        keep_per_kind: Frames to keep of each kind.

    Returns:
        The description saved as ``radioml_clean_about.json``.
    """
    per_snr = keep_per_kind // len(KEEP_SNRS)
    kept = len(KINDS) * per_snr * len(KEEP_SNRS)
    rng = np.random.default_rng(SEED)
    labels, seen, skipped = [], set(), 0
    iq_path = output / "radioml_clean_iq.npy"
    if iq_path.exists():
        raise FileExistsError(f"{iq_path} already exists; move it away first")
    with h5py.File(source, "r") as f:
        block = block_size(f)
        output.mkdir(parents=True, exist_ok=True)
        iq = np.lib.format.open_memmap(iq_path, mode="w+", dtype=np.int16, shape=(kept, 1024, 2))
        for k, kind in enumerate(KINDS):
            for snr in KEEP_SNRS:
                start = (k * len(SNRS) + SNRS.index(snr)) * block
                rows = slice(start, start + block)
                if (f["Y"][rows].argmax(axis=1) != k).any() or (f["Z"][rows] != snr).any():
                    raise ValueError(f"the file is not in the expected order at {kind}, {snr} dB")
                frames = f["X"][rows]
                peaks = np.abs(frames).max(axis=(1, 2))
                usable = usable_frames(frames, peaks, seen)
                skipped += block - len(usable)
                if len(usable) < per_snr:
                    raise ValueError(f"only {len(usable)} usable frames for {kind}, {snr} dB; {per_snr} needed")
                pick = np.sort(rng.choice(usable, per_snr, replace=False))
                n = len(labels)
                iq[n:n + per_snr] = np.round(frames[pick] / peaks[pick, None, None] * 32767)
                labels += [(n + j, kind, snr, start + i, repr(float(peaks[i]))) for j, i in enumerate(pick)]
            print(f"{k + 1:2d}/{len(KINDS)} {kind}", flush=True)
        iq.flush()
    with (output / "radioml_clean_labels.csv").open("w", newline="", encoding="utf8") as out:
        sheet = csv.writer(out)
        sheet.writerow(["row", "kind", "snr_db", "source_row", "peak"])
        sheet.writerows(labels)
    digest = hashlib.sha256()
    with iq_path.open("rb") as stream:
        while chunk := stream.read(1 << 24):
            digest.update(chunk)
    about = {
        "what": "The cleanest frames of RadioML 2018.01A, for mixing into our own empty-air recordings",
        "source": "DeepSig RadioML 2018.01A, https://www.kaggle.com/datasets/pinxau1000/radioml2018",
        "licence": "CC BY-NC-SA 4.0: credit DeepSig, non-commercial, share under the same licence",
        "changes": "Kept +28 and +30 dB only, picked at random, each frame scaled to its peak and stored as int16",
        "restore": "original = iq / 32767 * peak",
        "frames": kept, "frames_per_kind": keep_per_kind, "snr_db": list(KEEP_SNRS), "seed": SEED,
        "skipped_empty_or_repeated": skipped, "kinds": KINDS, "sha256": digest.hexdigest(),
    }
    (output / "radioml_clean_about.json").write_text(json.dumps(about, indent=2), encoding="utf8")
    return about


def main() -> None:
    """Extract from the command line, run from the project folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="the full GOLD_XYZ_OSC.0001_1024.hdf5")
    parser.add_argument("--output", type=Path, default=Path("data/raw/radioml_clean"))
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error(f"no file at {args.source}")
    if (args.output / "radioml_clean_iq.npy").exists():
        parser.error(f"{args.output} already holds an extract; to redo it, move that folder away first")
    about = extract(args.source, args.output)
    print(f"{about['frames']:,} clean signals -> {args.output}")


if __name__ == "__main__":
    main()
