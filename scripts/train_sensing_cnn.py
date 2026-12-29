"""Train the project's own network on our spectrum-sensing dataset.

It learns from the 'learn' slices and stops when 'tune' no longer improves. It never opens the two
exams; scripts/score_sensing_cnn.py does that once training is over.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import yaml

from scripts.build_sensing_dataset import CHUNK, FRAME
from scripts.check_sensing_dataset import load_labels

RUNS = Path("saved_models/checkpoints/sensing_cnn_v1")
MODELS = ("gap", "batchnorm", "baseline")


def prepare(iq: np.ndarray) -> np.ndarray:
    """Turn 16-bit receiver steps into what the network sees.

    Each slice loses its constant offset and its volume. Both belong to the receiver's setup, so a
    network that relied on them would fail on the next setup.

    Args:
        iq: Slices of shape (slices, samples, 2).
    """
    x = iq.astype(np.float32)
    x -= x.mean(axis=1, keepdims=True)
    return x / np.sqrt((x**2).mean(axis=(1, 2), keepdims=True))


def load_part(folder: Path, part: str, busy: np.ndarray, count: int | None = None,
              seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Load one part of the dataset, prepared for the network.

    Args:
        folder: Dataset folder.
        part: Name of the part.
        busy: Whether each of its slices holds a signal.
        count: Load only this many random slices, half of them busy.
        seed: Random seed for that choice.

    Returns:
        Prepared slices and their labels (1 = busy).
    """
    iq = np.load(folder / f"iq_{part}.npy", mmap_mode="r")
    rows = np.arange(len(iq))
    if count is not None:
        rng = np.random.default_rng(seed)
        rows = np.sort(np.concatenate([rng.choice(np.flatnonzero(busy == b), count // 2, replace=False)
                                       for b in (False, True)]))
    x = np.empty((len(rows), FRAME, 2), dtype=np.float32)
    for begin in range(0, len(rows), CHUNK):
        x[begin:begin + CHUNK] = prepare(np.asarray(iq[rows[begin:begin + CHUNK]]))
    return x, busy[rows].astype(np.int32)


def train(config: dict, output: Path, quick: bool = False) -> dict:
    """Train one network and keep its best version.

    Args:
        config: Contents of the settings file.
        output: New folder for the run.
        quick: Use a small sample and few epochs, only to show that everything works.

    Returns:
        A summary, also saved as ``run.json``.
    """
    import tensorflow as tf
    from src.models import get_model
    from src.training.keras_trainer import KerasSensingTrainer

    folder, small = Path(config["dataset"]), config["quick"] if quick else {}
    parts = load_labels(folder)
    x_learn, y_learn = load_part(folder, "learn", parts["learn"]["busy"], small.get("learn"), config["seed"])
    x_tune, y_tune = load_part(folder, "tune", parts["tune"]["busy"], small.get("tune"), config["seed"])
    epochs = small.get("epochs", config["epochs"])
    tf.keras.utils.set_random_seed(config["seed"])
    optimizer = {**config["optimizer"], "learning_rate": config["learning_rate"][config["model"]]}
    trainer = KerasSensingTrainer(get_model(config["model"]).to_keras(), optimizer, config["seed"])
    print(f"{config['model']} network, {len(x_learn):,} slices to learn from, up to {epochs} epochs", flush=True)
    started = time.perf_counter()

    def show(row: dict) -> None:
        """Print and save one finished epoch."""
        minutes, first = (time.perf_counter() - started) / 60, row["epoch"] == 1
        with (output / "progress.csv").open("a", newline="", encoding="utf8") as handle:
            sheet = csv.writer(handle)
            if first:
                sheet.writerow([*row, "minutes"])
            sheet.writerow([*row.values(), round(minutes, 2)])
        best = "  <- best so far" if trainer.best_epoch == row["epoch"] else ""
        print(f"epoch {row['epoch']:2d}  learn loss {row['loss']:.4f}  tune loss {row['val_loss']:.4f}  "
              f"tune right {row['val_accuracy']:.1%}  {minutes:.1f} min{best}", flush=True)
        if first:
            print(f"At this speed, all {epochs} epochs take about {minutes * epochs:.0f} min. It may stop sooner.", flush=True)

    trainer.fit(x_learn, y_learn, x_tune, y_tune, run_directory=output, epochs=epochs, batch_size=config["batch_size"],
                patience=config["patience"], min_delta=config["min_delta"], on_epoch=show)
    summary = {"config": config, "quick": quick, "learn_slices": len(x_learn), "tune_slices": len(x_tune),
               "best_epoch": trainer.best_epoch, "epochs_run": len(trainer.history),
               "minutes": round((time.perf_counter() - started) / 60, 1), "tensorflow": tf.__version__,
               "gpus": len(tf.config.list_physical_devices("GPU"))}
    (output / "run.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    return summary


def main() -> None:
    """Train from the command line, run from the project folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/configs/sensing_cnn_v1.yaml"))
    parser.add_argument("--model", choices=MODELS, help="network to train instead of the one in the settings file")
    parser.add_argument("--seed", type=int, help="random seed to use instead of the one in the settings file")
    parser.add_argument("--quick", action="store_true", help="a short trial, to see that everything works")
    parser.add_argument("--output", type=Path, help="new folder for the run")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf8"))
    config |= {k: v for k, v in (("model", args.model), ("seed", args.seed)) if v is not None}
    output = args.output or RUNS / f"{config['model']}-seed{config['seed']}{'-quick' if args.quick else ''}"
    if output.exists():
        parser.error(f"{output} already exists; pick another --seed, or a new folder with --output")
    summary = train(config, output, args.quick)
    print(f"Done in {summary['minutes']} min; the best epoch was {summary['best_epoch']}. Next:")
    print(f"  python -m scripts.score_sensing_cnn --run {output.as_posix()}")


if __name__ == "__main__":
    main()
