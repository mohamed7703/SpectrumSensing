"""Check our spectrum-sensing dataset and score three detectors on its two exams.

The first exam is mixed data from a stretch of air no detector has seen. The final exam is real signals
received over antennas. Every detector's line is set on empty air for about 1% false alarms.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from scripts.build_sensing_dataset import CHUNK, FRAME, _read_steps, add_to_air, make_signals

FALSE_ALARMS = 0.01      # allowed share of empty slices called busy
BINS = np.arange(FRAME) - FRAME // 2
CENTRE = np.abs(BINS) <= 12   # the receiver's own mark
EDGE = np.abs(BINS) >= 470    # where the receiver's filter falls away
WINDOW = np.hanning(FRAME)
WIDE, NARROW, TONE = 0.084, 0.05, 0.002  # half-width of digital signals, AM and FM, and a plain tone


def spectrum(iq: np.ndarray) -> np.ndarray:
    """Return each slice's power spectrum, lowest frequency first.

    Args:
        iq: Slices of shape (slices, samples, 2).
    """
    signal = iq[..., 0].astype(np.float32) + 1j * iq[..., 1].astype(np.float32)
    return np.abs(np.fft.fftshift(np.fft.fft(signal * WINDOW, axis=1), axes=1)) ** 2


def loudness(iq: np.ndarray) -> np.ndarray:
    """Return each slice's average power: all the simple detector uses.

    Args:
        iq: Slices of shape (slices, samples, 2).
    """
    return (iq.astype(np.float32) ** 2).sum(axis=2).mean(axis=1)


def ai_features(iq: np.ndarray) -> np.ndarray:
    """Describe each slice for the AI model without using its overall volume.

    Args:
        iq: Slices of shape (slices, samples, 2).

    Returns:
        37 numbers per slice: strongest peak, strongest stretch at four widths, unevenness in time,
        and the spectrum in 32 steps, all relative to the slice's own background.
    """
    power, usable = spectrum(iq), ~CENTRE & ~EDGE
    power /= np.median(power[:, usable], axis=1, keepdims=True)
    running = np.cumsum(np.where(usable, power, 1.44), axis=1)  # 1.44 = mean / median of plain noise
    peaks = [power[:, usable].max(axis=1)]
    peaks += [(running[:, w:] - running[:, :-w]).max(axis=1) / w for w in (4, 16, 64, 160)]
    energy = (iq.astype(np.float32) ** 2).sum(axis=2)
    uneven = (energy**2).mean(axis=1) / energy.mean(axis=1) ** 2
    shape = power.reshape(len(iq), 32, -1).mean(axis=2)
    return np.column_stack([10 * np.log10(np.array(peaks)).T, uneven, 10 * np.log10(shape)]).astype(np.float32)


def focused_score(power: np.ndarray, background: np.ndarray, place: np.ndarray, width: np.ndarray) -> np.ndarray:
    """Compare the power where a signal is known to be with the power everywhere else.

    Args:
        power: Power spectra from ``spectrum``.
        background: Average spectrum of the setup's empty air.
        place: Told frequency of each slice, in cycles per sample.
        width: Told half-width of each slice, in cycles per sample.
    """
    level = power / background
    inside = np.abs(BINS / FRAME - place[:, None]) <= width[:, None]
    inside, outside = inside & ~CENTRE, ~inside & ~CENTRE & ~EDGE
    return (level * inside).sum(axis=1) / np.maximum(inside.sum(axis=1), 1) / ((level * outside).sum(axis=1) / outside.sum(axis=1))


def in_chunks(work: Callable[[np.ndarray], np.ndarray], iq: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Apply ``work`` to selected slices a chunk at a time, on four threads.

    Args:
        work: Function from slices to one result row per slice.
        iq: Slices on disk.
        rows: Rows to process, in increasing order.
    """
    pieces = [rows[i:i + CHUNK] for i in range(0, len(rows), CHUNK)]
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(lambda piece: work(np.asarray(iq[piece])), pieces)))


def load_labels(folder: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read the label sheet as one set of columns per part.

    Args:
        folder: Dataset folder.
    """
    with (folder / "labels.csv").open(encoding="utf8") as handle:
        rows = list(csv.DictReader(handle))
    number = lambda values: np.array([float(v or "nan") for v in values])
    parts = {}
    for part in dict.fromkeys(r["part"] for r in rows):
        mine = [r for r in rows if r["part"] == part]
        parts[part] = {"busy": np.array([r["busy"] == "1" for r in mine]), "kind": np.array([r["kind"] for r in mine]),
                       "air_file": np.array([r["air_file"] for r in mine]),
                       **{k: number(r[k] for r in mine) for k in ("snr_db", "shift", "fade_db", "air_slice", "radioml_row")}}
    return parts


def check_reuse(folder: Path, parts: dict) -> dict:
    """Count anything that appears more than once: air, RadioML frames, or whole slices.

    Args:
        folder: Dataset folder.
        parts: Label columns from ``load_labels``.
    """
    mixed = [p for name, p in parts.items() if name != "final"]
    air = np.concatenate([p["air_slice"] for p in mixed])
    radioml = np.concatenate([p["radioml_row"][p["busy"]] for p in mixed])
    seen = []
    for name in parts:
        iq = np.load(folder / f"iq_{name}.npy", mmap_mode="r")
        for i in range(0, len(iq), CHUNK):
            seen += [hashlib.blake2b(s.tobytes(), digest_size=16).digest() for s in np.asarray(iq[i:i + CHUNK])]
    return {"slices": len(seen), "repeated_slices": len(seen) - len(set(seen)),
            "repeated_air": len(air) - len(np.unique(air)), "repeated_radioml": len(radioml) - len(np.unique(radioml))}


def check_labels(folder: Path, recipe: dict, labels: dict, part: str = "exam", per_strength: int = 400) -> dict:
    """Rebuild signals from the label sheet and measure how strongly each is really present.

    Args:
        folder: Dataset folder.
        recipe: The recipe the dataset was built with.
        labels: Label columns of one part.
        part: Name of that part.
        per_strength: Busy slices to measure at each strength.

    Returns:
        For each strength: typical error and the error 95% stay within, in dB, and the power in busy
        slices that neither the air nor the signal explains, as a percentage of the air.
    """
    iq = np.load(folder / f"iq_{part}.npy", mmap_mode="r")
    radioml = np.load(Path(recipe["signals"]["folder"]) / "radioml_clean_iq.npy", mmap_mode="r")
    report = {}
    for strength in recipe["signals"]["snr_db"]:
        rows = np.flatnonzero(labels["busy"] & (labels["snr_db"] == strength))
        rows = rows[np.linspace(0, len(rows) - 1, min(per_strength, len(rows))).astype(int)]
        air = _read_steps(Path(recipe["air"]["path"]), labels["air_slice"][rows].astype(int))
        frames = np.stack([radioml[int(r)] for r in labels["radioml_row"][rows]]).astype(float)
        signal = make_signals(frames, labels["shift"][rows], labels["fade_db"][rows])
        mine, power = np.asarray(iq[rows]).astype(float), (air**2).sum(axis=2).mean(axis=1)
        gain = (signal * (mine - air)).sum(axis=(1, 2)) / FRAME
        error = 20 * np.log10(np.maximum(gain, 1e-9)) - 10 * np.log10(power) - strength
        ideal = np.sqrt(power * 10 ** (strength / 10))[:, None, None] * signal
        extra = (mine**2 - air**2 - ideal**2 - 2 * air * ideal).sum(axis=2).mean(axis=1) / power
        report[str(strength)] = {"typical_error_db": round(float(np.median(error)), 3),
                                 "within_db_95": round(float(np.percentile(np.abs(error), 95)), 3),
                                 "unexplained_power_percent": round(100 * float(extra.mean()), 2)}
    return report


def check_cheating(recipe: dict, labels: dict, count: int = 32000, seed: int = 11) -> dict:
    """Train a model to spot busy slices whose signals are far too weak to notice (-40 dB).

    It sees everything the AI sees plus loudness and the mix of receiver steps, so any mark left by
    the recipe itself would lift it above guessing.

    Args:
        recipe: The recipe the dataset was built with.
        labels: Label columns of the learning part.
        count: Slices in each pile.
        seed: Random seed.

    Returns:
        Share of unseen slices it gets right, where 0.5 is guessing, and how far luck alone moves it.
    """
    rng = np.random.default_rng(seed)
    path = Path(recipe["air"]["path"])
    radioml = np.load(Path(recipe["signals"]["folder"]) / "radioml_clean_iq.npy", mmap_mode="r")
    free, busy = (np.sort(rng.choice(np.flatnonzero(labels["busy"] == b), count, replace=False)) for b in (False, True))

    def describe(rows: np.ndarray, add: bool) -> np.ndarray:
        out = []
        for i in range(0, count, CHUNK):
            here = rows[i:i + CHUNK]
            air = _read_steps(path, labels["air_slice"][here].astype(int))
            if add:
                frames = np.stack([radioml[int(r)] for r in labels["radioml_row"][here]]).astype(float)
                power = (air**2).sum(axis=2).mean(axis=1) * 1e-4
                signal = make_signals(frames, labels["shift"][here], labels["fade_db"][here])
                air = add_to_air(air, signal * np.sqrt(power)[:, None, None], rng)
            steps = np.stack([(air == s).mean(axis=(1, 2)) for s in range(-6, 7)], axis=1)
            out.append(np.column_stack([ai_features(air), loudness(air), steps]))
        return np.concatenate(out)

    piles = [describe(free, False), describe(busy, True)]
    order = [rng.permutation(count) for _ in piles]
    cut = count * 3 // 4
    learn = np.vstack([pile[o[:cut]] for pile, o in zip(piles, order)])
    exam = np.vstack([pile[o[cut:]] for pile, o in zip(piles, order)])
    truth = lambda n: np.repeat([0, 1], n)
    model = HistGradientBoostingClassifier(max_iter=150, random_state=1).fit(learn, truth(cut))
    right = float((model.predict(exam) == truth(count - cut)).mean())
    return {"right": round(right, 4), "luck": round(1 / np.sqrt(len(exam)), 4), "slices": len(exam)}


def score_first_exam(folder: Path, parts: dict, model: HistGradientBoostingClassifier, seed: int = 12) -> dict:
    """Score the three detectors on mixed slices from unseen air.

    Args:
        folder: Dataset folder.
        parts: Label columns from ``load_labels``.
        model: Trained AI model.
        seed: Random seed for where the focused detector listens in empty slices.
    """
    rng, scores = np.random.default_rng(seed), {}
    load = lambda name: np.load(folder / f"iq_{name}.npy", mmap_mode="r")
    line_iq, line = load("line"), np.flatnonzero(~parts["line"]["busy"])
    background = in_chunks(spectrum, line_iq, line[::4]).mean(axis=0)
    labels, iq = parts["exam"], load("exam")
    rows, busy = np.arange(len(iq)), labels["busy"]
    for name, work in (("simple", loudness), ("ai", lambda x: model.predict_proba(ai_features(x))[:, 1])):
        limit = np.quantile(in_chunks(work, line_iq, line), 1 - FALSE_ALARMS)
        scores[name] = in_chunks(work, iq, rows) > limit
    limit_shift = np.nanmax(np.abs(labels["shift"]))
    width = np.where([k.startswith("AM") or k == "FM" for k in labels["kind"]], NARROW, WIDE)
    width[~busy] = rng.permutation(np.resize(width[busy], (~busy).sum()))
    place = np.where(busy, labels["shift"], rng.uniform(-limit_shift, limit_shift, len(rows)))
    line_place = rng.uniform(-limit_shift, limit_shift, len(line))
    scores["focused"] = np.zeros(len(rows), dtype=bool)
    for w in (WIDE, NARROW):
        told = lambda source, where, places: np.concatenate([
            focused_score(spectrum(np.asarray(source[where[i:i + CHUNK]])), background, places[i:i + CHUNK],
                          np.full(len(where[i:i + CHUNK]), w)) for i in range(0, len(where), CHUNK)])
        limit, mine = np.quantile(told(line_iq, line, line_place), 1 - FALSE_ALARMS), np.flatnonzero(width == w)
        scores["focused"][mine] = told(iq, mine, place[mine]) > limit
    share = lambda hits, pick: round(float(hits[pick].mean()), 4)
    strengths = np.unique(labels["snr_db"][busy])
    return {name: {"false_alarms": share(hits, ~busy),
                   "caught": {str(int(s)): share(hits, busy & (labels["snr_db"] == s)) for s in strengths},
                   "caught_by_kind_at_-10": {k: share(hits, (labels["kind"] == k) & (labels["snr_db"] == -10))
                                             for k in np.unique(labels["kind"][busy])}}
            for name, hits in scores.items()}


def score_final_exam(folder: Path, recipe: dict, parts: dict, model: HistGradientBoostingClassifier) -> dict:
    """Score the three detectors on real signals, with each line set again on this setup's empty air.

    False alarms are measured on each empty recording with the line set on the others.

    Args:
        folder: Dataset folder.
        recipe: The recipe the dataset was built with.
        parts: Label columns from ``load_labels``.
        model: Trained AI model.
    """
    labels, line = parts["final"], np.load(folder / "iq_line.npy", mmap_mode="r")
    iq = np.asarray(np.load(folder / "iq_final.npy", mmap_mode="r"))
    free, power = ~labels["busy"], spectrum(iq)
    tone = np.full(len(iq), np.nanmedian(labels["shift"]))
    ai = model.predict_proba(ai_features(iq))[:, 1]
    score = {"simple": lambda _: loudness(iq), "ai": lambda _: ai,
             "focused": lambda empty: focused_score(power, power[empty].mean(axis=0), tone, np.full(len(iq), TONE))}
    edges = recipe["final"]["snr_edges_db"]
    report = {"slices": {}, "recordings": {}}
    for name, compute in score.items():
        alarms = []
        for recording in np.unique(labels["air_file"][free]):
            others = free & (labels["air_file"] != recording)
            values = compute(others)
            alarms.append(round(float((values[free & ~others] > np.quantile(values[others], 1 - FALSE_ALARMS)).mean()), 4))
        values = compute(free)
        hits, caught = values > np.quantile(values[free], 1 - FALSE_ALARMS), {}
        for low, high in zip(edges, edges[1:]):
            group = labels["busy"] & (labels["snr_db"] >= low) & (labels["snr_db"] < high)
            caught[f"{low} to {high}"] = round(float(hits[group].mean()), 4)
            report["slices"][f"{low} to {high}"] = int(group.sum())
            report["recordings"][f"{low} to {high}"] = len(np.unique(labels["air_file"][group]))
        report[name] = {"false_alarms": alarms, "caught": caught}
    judge = lambda x: model.predict_proba(ai_features(x))[:, 1]
    old = np.quantile(in_chunks(judge, line, np.flatnonzero(~parts["line"]["busy"])), 1 - FALSE_ALARMS)
    report["ai"]["false_alarms_if_line_not_reset"] = round(float((ai[free] > old).mean()), 4)
    return report


def main() -> None:
    """Run every check and score, and save them beside the dataset as ``report.json``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    folder = parser.parse_args().dataset
    recipe = json.loads((folder / "manifest.json").read_text(encoding="utf8"))["recipe"]
    parts = load_labels(folder)
    report = {"reuse": check_reuse(folder, parts), "labels": check_labels(folder, recipe, parts["exam"]),
              "cheat_test": check_cheating(recipe, parts["learn"])}
    print(json.dumps(report, indent=1), flush=True)
    described = {p: in_chunks(ai_features, np.load(folder / f"iq_{p}.npy", mmap_mode="r"), np.arange(len(parts[p]["busy"])))
                 for p in ("learn", "tune")}
    model = HistGradientBoostingClassifier(max_iter=600, early_stopping=True, n_iter_no_change=20, random_state=1)
    model.fit(described["learn"], parts["learn"]["busy"], X_val=described["tune"], y_val=parts["tune"]["busy"])
    report |= {"ai_rounds": int(model.n_iter_), "first_exam": score_first_exam(folder, parts, model),
               "final_exam": score_final_exam(folder, recipe, parts, model)}
    (folder / "report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps({k: report[k] for k in ("ai_rounds", "first_exam", "final_exam")}, indent=1))


if __name__ == "__main__":
    main()
