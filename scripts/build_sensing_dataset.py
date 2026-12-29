"""Build our own spectrum-sensing dataset: clean RadioML signals placed inside our own empty air.

Pouring recordings from different equipment together lets a model tell the equipment apart instead of
finding signals. Here busy and free slices share the same air, taken in neighbouring pairs, so the
signal is the only difference between them.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy.special import ndtr, ndtri
import yaml

FRAME = 1024         # samples per slice
STEPS = 32767        # receiver steps per unit amplitude: recordings store whole steps / 32767
CHUNK = 1024         # slices handled at a time
TONE_SHIFT = 0.24947  # tone frequency / sample rate in the December recordings
FIELDS = ("part", "row", "busy", "kind", "snr_db", "shift", "fade_db", "air_file", "air_slice", "radioml_row")


def add_to_air(air: np.ndarray, signal: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add a signal to recorded air as if the receiver had heard both at once.

    The recording only keeps whole steps. Each sample is first given back a plausible unrounded value,
    drawn from the slice's own bell curve within that step, then the signal is added and the sum is
    rounded once. Adding straight to the rounded air would lose weak signals or add hiss to busy slices.

    Args:
        air: Recorded air in whole receiver steps, shape (slices, samples, 2).
        signal: Signal in receiver steps, same shape.
        rng: Random generator.

    Returns:
        The mixture in whole receiver steps; identical to ``air`` where the signal is zero.
    """
    mean = air.mean(axis=1, keepdims=True)
    spread = np.sqrt(air.var(axis=1, keepdims=True) - 1 / 12)
    low, high = ndtr((air - 0.5 - mean) / spread), ndtr((air + 0.5 - mean) / spread)
    unrounded = mean + spread * ndtri(low + (high - low) * rng.random(air.shape))
    return np.round(np.clip(unrounded, air - 0.4999, air + 0.4999) + signal)


def make_signals(frames: np.ndarray, shift: np.ndarray, fade_db: np.ndarray) -> np.ndarray:
    """Move RadioML frames in frequency, apply a fade, and scale each to an average power of 1.

    Args:
        frames: RadioML frames, shape (slices, samples, 2).
        shift: Frequency move per slice, in cycles per sample.
        fade_db: Change in level from the start to the end of each slice.

    Returns:
        Signals of shape (slices, samples, 2).
    """
    time = np.arange(FRAME)
    turn = np.exp(2j * np.pi * shift[:, None] * time)
    level = 10 ** (fade_db[:, None] * (time / FRAME - 0.5) / 20)
    signal = (frames[..., 0] + 1j * frames[..., 1]) * turn * level
    signal /= np.sqrt((np.abs(signal) ** 2).mean(axis=1, keepdims=True))
    return np.stack([signal.real, signal.imag], axis=2)


def fade_rates(labels: list[dict], files: list[str], span: int) -> np.ndarray:
    """Measure how much real signals changed in level per slice.

    Args:
        labels: Rows of the per-slice label sheet of the antenna recordings.
        files: Recordings to use, as ``folder/file``.
        span: Slices over which each change is averaged.

    Returns:
        Level changes in dB per slice, pooled over the recordings.
    """
    rates = []
    for name in files:
        level = np.array([float(r["tone_dbfs"] or "nan") for r in labels if f"{r['folder']}/{r['file']}" == name])
        change = (level[span:] - level[:-span]) / span
        rates.append(change[np.isfinite(change)])
    return np.concatenate(rates)


def share_out_signals(labels: list[dict], strengths: list[int], counts: dict[str, int],
                      rng: np.random.Generator) -> dict[str, list[tuple[int, str, int]]]:
    """Give every RadioML frame to one part and one strength.

    Neighbouring RadioML frames may come from the same original signal, so each kind is cut into
    whole stretches, one per part, before strengths are dealt out at random within a part.

    Args:
        labels: Rows of the RadioML label sheet.
        strengths: Signal strengths in dB.
        counts: Frames per kind and strength in each part; all even.
        rng: Random generator.

    Returns:
        For each part, a shuffled list of (RadioML row, kind, strength).
    """
    blocks: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for r in labels:
        blocks.setdefault((r["kind"], r["snr_db"]), []).append((int(r["source_row"]), int(r["row"])))
    shared: dict[str, list[tuple[int, str, int]]] = {part: [] for part in counts}
    for (kind, _), rows in blocks.items():
        ordered = [row for _, row in sorted(rows)]
        if len(ordered) != len(strengths) * sum(counts.values()) // 2:
            raise ValueError(f"{kind}: {len(ordered)} RadioML frames do not fill the plan exactly")
        for part, count in counts.items():
            mine, ordered = ordered[: len(strengths) * count // 2], ordered[len(strengths) * count // 2:]
            levels = rng.permutation(np.repeat(strengths, count // 2))
            shared[part] += [(row, kind, int(level)) for row, level in zip(mine, levels)]
    return {part: [items[i] for i in rng.permutation(len(items))] for part, items in shared.items()}


def _read_steps(path: Path, slices: np.ndarray) -> np.ndarray:
    """Read slices of a complex64 recording as whole receiver steps."""
    recording = np.memmap(path, "<f4", "r")
    picked = np.stack([recording[2 * FRAME * i: 2 * FRAME * (i + 1)] for i in slices])
    return np.round(picked.astype(float) * STEPS).reshape(-1, FRAME, 2)


def _write_part(path: Path, chunks: Iterator[np.ndarray], total: int) -> None:
    """Write chunks of slices to one new .npy file of 16-bit steps."""
    output = np.lib.format.open_memmap(path, mode="w+", dtype=np.int16, shape=(total, FRAME, 2))
    done = 0
    for chunk in chunks:
        if np.abs(chunk).max() > STEPS:
            raise ValueError("a mixture is louder than the receiver can record")
        output[done:done + len(chunk)] = chunk
        done += len(chunk)
    output.flush()


def build_part(config: dict, part: str, first: int, items: list[tuple[int, str, int]], rates: np.ndarray,
               rng: np.random.Generator, folder: Path) -> list[tuple]:
    """Build one part: neighbouring slices of air in pairs, one left free and one given a signal.

    Args:
        config: The recipe.
        part: Name of the part.
        first: First slice of air to use.
        items: Signals for this part as (RadioML row, kind, strength).
        rates: Real fade rates to draw from, dB per slice.
        rng: Random generator.
        folder: Dataset folder.

    Returns:
        Label rows in ``FIELDS`` order.
    """
    air_path, count = Path(config["air"]["path"]), len(items)
    radioml = np.load(Path(config["signals"]["folder"]) / "radioml_clean_iq.npy", mmap_mode="r")
    busy = np.zeros(2 * count, dtype=bool)
    busy[2 * np.arange(count) + rng.integers(0, 2, count)] = True
    which = np.cumsum(busy) - 1
    limit = config["signals"]["max_shift"]
    shift, fade = np.round(rng.uniform(-limit, limit, count), 6), np.round(rng.choice(rates, count), 5)
    source = np.array([row for row, _, _ in items])
    strength = np.array([level for _, _, level in items], dtype=float)

    def chunks() -> Iterator[np.ndarray]:
        for begin in range(0, 2 * count, CHUNK):
            here = np.arange(begin, min(begin + CHUNK, 2 * count))
            air = _read_steps(air_path, first + here)
            on, mine = busy[here], which[here][busy[here]]
            power = (air[on] ** 2).sum(axis=2).mean(axis=1) * 10 ** (strength[mine] / 10)
            order = np.argsort(source[mine])
            frames = np.empty((len(mine), FRAME, 2))
            frames[order] = radioml[source[mine][order]]
            signal = make_signals(frames, shift[mine], fade[mine]) * np.sqrt(power)[:, None, None]
            air[on] = add_to_air(air[on], signal, rng)
            yield air

    _write_part(folder / f"iq_{part}.npy", chunks(), 2 * count)
    return [(part, i, 1, items[which[i]][1], items[which[i]][2], shift[which[i]], fade[which[i]],
             air_path.name, first + i, items[which[i]][0]) if busy[i]
            else (part, i, 0, "", "", "", "", air_path.name, first + i, "") for i in range(2 * count)]


def build_final(config: dict, labels: list[dict], rng: np.random.Generator, folder: Path) -> list[tuple]:
    """Collect the final exam: real signals and empty air received over antennas, never mixed.

    Args:
        config: The recipe.
        labels: Rows of the per-slice label sheet of the antenna recordings.
        rng: Random generator.
        folder: Dataset folder.

    Returns:
        Label rows in ``FIELDS`` order.
    """
    plan, chosen = config["final"], []
    usable = [(f"{r['folder']}/{r['file']}", int(r["frame"]), r["label"] == "1", float(r["snr_db"] or "nan"))
              for r in labels if r["interference"] == "0"]
    chosen += [(name, i, 0, "") for name, i, signal, _ in usable if not signal]
    edges = plan["snr_edges_db"]
    for low, high in zip(edges, edges[1:]):
        by_file: dict[str, list[tuple]] = {}
        for name, i, signal, snr in usable:
            if signal and low <= snr < high and name not in config["fades"]["files"]:
                by_file.setdefault(name, []).append((name, i, 1, snr))
        ranked = [(rank, rows[j]) for rows in by_file.values() for rank, j in enumerate(rng.permutation(len(rows)))]
        chosen += [row for _, row in sorted(ranked, key=lambda pair: pair[0])[: plan["per_group"]]]
    chosen.sort()
    root = Path(plan["captures"])
    names = sorted({name for name, *_ in chosen})
    _write_part(folder / "iq_final.npy",
                (_read_steps(root / name, np.array([i for n, i, *_ in chosen if n == name])) for name in names), len(chosen))
    return [("final", row, busy, "tone" if busy else "", snr, TONE_SHIFT if busy else "", "", name, i, "")
            for row, (name, i, busy, snr) in enumerate(chosen)]


def _fingerprint(path: Path) -> dict:
    """Return a file's size and SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return {"bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def build(config: dict, folder: Path) -> dict:
    """Build the whole dataset into a new folder.

    Args:
        config: The recipe.
        folder: Folder to create; an existing one is never overwritten.

    Returns:
        The manifest, also saved as ``manifest.json``.
    """
    signals, air = config["signals"], config["air"]
    with (Path(signals["folder"]) / "radioml_clean_labels.csv").open(encoding="utf8") as handle:
        radioml_labels = list(csv.DictReader(handle))
    with Path(config["fades"]["labels"]).open(encoding="utf8") as handle:
        capture_labels = list(csv.DictReader(handle))
    counts = signals["per_kind_and_strength"]
    seeds = np.random.SeedSequence(config["seed"]).spawn(len(counts) + 2)
    shared = share_out_signals(radioml_labels, signals["snr_db"], counts, np.random.default_rng(seeds[0]))
    needed = air["first_slice"] + 2 * sum(map(len, shared.values())) + air["gap_slices"] * (len(counts) - 1)
    available = Path(air["path"]).stat().st_size // (8 * FRAME)
    if needed > available:
        raise ValueError(f"the recipe needs {needed} slices of air; the recording has {available}")
    rates = fade_rates(capture_labels, config["fades"]["files"], config["fades"]["span"])
    folder.mkdir(parents=True)
    rows, first = [], air["first_slice"]
    for part, seed in zip(counts, seeds[2:]):
        rows += build_part(config, part, first, shared[part], rates, np.random.default_rng(seed), folder)
        first += 2 * len(shared[part]) + air["gap_slices"]
        print(f"{part}: {2 * len(shared[part]):,} slices", flush=True)
    rows += build_final(config, capture_labels, np.random.default_rng(seeds[1]), folder)
    with (folder / "labels.csv").open("w", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    inputs = [Path(air["path"]), Path(signals["folder"]) / "radioml_clean_iq.npy",
              Path(signals["folder"]) / "radioml_clean_labels.csv", Path(config["fades"]["labels"])]
    manifest = {"recipe": config, "slices": {p: sum(r[0] == p for r in rows) for p in (*counts, "final")},
                "files": {p.name: _fingerprint(p) for p in sorted(folder.iterdir())},
                "inputs": {p.name: _fingerprint(p) for p in inputs}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def main() -> None:
    """Build the dataset from the command line, run from the project folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/sensing_dataset_v1.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output folder already exists; choose a new one")
    manifest = build(yaml.safe_load(args.config.read_text(encoding="utf8")), args.output)
    print(f"{sum(manifest['slices'].values()):,} slices -> {args.output}")


if __name__ == "__main__":
    main()
