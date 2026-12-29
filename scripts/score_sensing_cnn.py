"""Score a trained network on the dataset's two exams, beside the detectors we already have.

The first exam is mixed data from a stretch of air the network has never seen. The final exam is real
signals received over antennas. The line is set on empty air for about 1% false alarms, and set again
for the final exam because that is a different setup.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.build_sensing_dataset import CHUNK
from scripts.check_sensing_dataset import FALSE_ALARMS, load_labels
from scripts.train_sensing_cnn import prepare

REFERENCE = Path("results/sensing_dataset_v1/reference_scores.json")
NAMES = {"simple": "Simple (loudness)", "ai": "Small AI", "focused": "Focused (told where)", "cnn": "This network"}


def set_line(empty_scores: np.ndarray) -> float:
    """Return the score that about 1% of empty slices exceed.

    Args:
        empty_scores: Network scores of slices known to be empty.
    """
    return float(np.quantile(empty_scores, 1 - FALSE_ALARMS))


def first_exam(scores: np.ndarray, labels: dict, line: float) -> dict:
    """Score the mixed exam.

    Args:
        scores: Network score of every slice in the exam.
        labels: Its label columns.
        line: Slices scoring above this are called busy.

    Returns:
        False alarms, and the share of signals caught by strength and by kind at -10 dB.
    """
    hits, busy, snr = scores > line, labels["busy"], labels["snr_db"]
    share = lambda pick: round(float(hits[pick].mean()), 4)
    return {"false_alarms": share(~busy),
            "caught": {str(int(s)): share(busy & (snr == s)) for s in np.unique(snr[busy])},
            "caught_by_kind_at_-10": {str(k): share((labels["kind"] == k) & (snr == -10))
                                      for k in np.unique(labels["kind"][busy & (snr == -10)])}}


def final_exam(scores: np.ndarray, labels: dict, edges: list[float], old_line: float) -> dict:
    """Score the exam of real signals, with the line set again on that setup's own empty air.

    False alarms are measured on each empty recording with the line set on the others.

    Args:
        scores: Network score of every slice in the exam.
        labels: Its label columns.
        edges: Limits of the strength groups, in dB.
        old_line: Line set on the mixed data, to show what happens when it isn't set again.
    """
    free, alarms, caught = ~labels["busy"], [], {}
    for recording in np.unique(labels["air_file"][free]):
        mine = labels["air_file"] == recording
        alarms.append(round(float((scores[free & mine] > set_line(scores[free & ~mine])).mean()), 4))
    line = set_line(scores[free])
    for low, high in zip(edges, edges[1:]):
        group = labels["busy"] & (labels["snr_db"] >= low) & (labels["snr_db"] < high)
        caught[f"{low} to {high}"] = round(float((scores[group] > line).mean()), 4)
    return {"false_alarms": alarms, "caught": caught,
            "false_alarms_if_line_not_reset": round(float((scores[free] > old_line).mean()), 4)}


def table(exam: dict[str, dict], title: str) -> str:
    """Lay out one exam as text, one detector per line, for signals up to 0 dB in the first exam.

    Args:
        exam: Scores of each detector.
        title: What to print above it.
    """
    groups = [g for g in exam["cnn"]["caught"] if " to " in g or int(g) <= 0]
    width = max(map(len, groups)) + 3
    lines = [title, f"{'dB':<22}" + "".join(g.rjust(width) for g in groups) + "   false alarms"]
    for name, facts in exam.items():
        alarms = np.atleast_1d(facts["false_alarms"])
        spread = f"{alarms.min():.1%}" + (f" to {alarms.max():.1%}" if len(alarms) > 1 else "")
        lines.append(f"{NAMES[name]:<22}" + "".join(f"{facts['caught'][g]:.0%}".rjust(width) for g in groups) + f"   {spread}")
    return "\n".join(lines)


def score(run: Path, folder: Path) -> dict:
    """Score a finished run on both exams.

    Args:
        run: Folder with the trained network, ``best.keras``.
        folder: Dataset folder.

    Returns:
        Scores of both exams, also saved as ``scores.json`` in the run's folder.
    """
    import tensorflow as tf

    model = tf.keras.models.load_model(run / "best.keras", compile=False, safe_mode=True)
    edges = json.loads((folder / "manifest.json").read_text(encoding="utf8"))["recipe"]["final"]["snr_edges_db"]
    parts, scores = load_labels(folder), {}
    for part in ("line", "exam", "final"):
        iq = np.load(folder / f"iq_{part}.npy", mmap_mode="r")
        scores[part] = np.concatenate([model.predict_on_batch(prepare(np.asarray(iq[i:i + CHUNK]))).reshape(-1)
                                       for i in range(0, len(iq), CHUNK)])
    line = set_line(scores["line"][~parts["line"]["busy"]])
    result = {"first_exam": first_exam(scores["exam"], parts["exam"], line),
              "final_exam": final_exam(scores["final"], parts["final"], edges, line)}
    (run / "scores.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main() -> None:
    """Score from the command line, run from the project folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="folder made by train_sensing_cnn")
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/sensing_dataset_v1"))
    args = parser.parse_args()
    if not (args.run / "best.keras").is_file():
        parser.error(f"no trained network in {args.run}")
    result, reference = score(args.run, args.dataset), json.loads(REFERENCE.read_text(encoding="utf8"))
    for exam, title in (("first_exam", "FIRST EXAM: mixed signals caught, by strength"),
                        ("final_exam", "FINAL EXAM: real December signals caught, by strength")):
        known = {name: reference[exam][name] for name in NAMES if name in reference[exam]}
        print("\n" + table({**known, "cnn": result[exam]}, title))
    unset = result["final_exam"]["false_alarms_if_line_not_reset"]
    print(f"\nWithout setting the line again for December, this network's false alarms are {unset:.0%}.")
    print(f"Saved in {(args.run / 'scores.json').as_posix()}")


if __name__ == "__main__":
    main()
