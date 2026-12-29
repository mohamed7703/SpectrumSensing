"""Label every 1024-sample frame of the 915 MHz tone captures with its own measured SNR.

The captures were made over antennas and the tone fades within a recording, so neither the generator
setting nor a per-file average describes a frame. SNR here is tone power over noise power in the full
recorded bandwidth, both measured inside the same frame; other transmitters count as noise and are flagged. It does not depend on the sample rate.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re

import numpy as np

FRAME = 1024                # matches num_samples_per_frame in experiments/configs/sdr_config.yaml
TONE_CYCLES = 0.24947       # tone frequency / sample rate; the captures stay within +-1.2e-4 of this
GUARD_BINS = 50             # FFT bins each side of the tone left out of the noise estimate
DETECT = 10.0               # tone bin must exceed noise by this ratio (noise-only chance about 5e-5)
INTERFERENCE_DB = 2.0       # frame noise this far above the noise-only recordings is flagged
NAME = re.compile(r"(noise|sig)_915MHz_g30(?:_gen(-?\d+)dBm)?_r(\d+)\.cfile")
FIELDS = ("folder", "file", "gen_dbm", "rep", "frame", "label", "tone_dbfs", "noise_dbfs", "snr_db", "interference")


def _text(value: float) -> str:
    """Format a dB value, leaving unmeasurable ones blank."""
    return "" if np.isnan(value) else f"{value:.2f}"


def measure_frames(iq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Measure tone power, noise power and SNR in each complete frame.

    Args:
        iq: Complex baseband samples; a trailing partial frame is ignored.

    Returns:
        Tone (dBFS), noise (dBFS) and SNR (dB) per frame. Tone and SNR are NaN where the tone
        cannot be told apart from noise, mostly below -18 dB SNR. Values under -15 dB read high,
        because only the strongest of those frames pass the detection test.
    """
    frames = iq[: len(iq) // FRAME * FRAME].reshape(-1, FRAME)
    window = np.hanning(FRAME)
    energy = np.sum(window**2)
    spectrum = np.abs(np.fft.fft(frames * window, axis=1)) ** 2 / energy
    offset = np.abs(np.arange(FRAME) - TONE_CYCLES * FRAME)
    noise = spectrum[:, np.minimum(offset, FRAME - offset) > GUARD_BINS].mean(axis=1)
    reference = window * np.exp(-2j * np.pi * TONE_CYCLES * np.arange(FRAME))
    tone_bin = np.abs(frames @ reference) ** 2 / energy
    tone = np.where(tone_bin > DETECT * noise, (tone_bin - noise) * energy / window.sum() ** 2, np.nan)
    return 10 * np.log10(tone), 10 * np.log10(noise), 10 * np.log10(tone / noise)


def label_folder(root: Path, output: Path) -> int:
    """Write one CSV row per frame for every recording under ``root``.

    Args:
        root: Folder searched recursively for ``.cfile`` recordings (complex64).
        output: New CSV file; an existing file is never overwritten.

    Returns:
        Number of labelled frames.
    """
    measured = []
    for path in sorted(root.rglob("*.cfile")):
        match = NAME.fullmatch(path.name)
        if match is None:
            raise ValueError(f"unexpected recording name: {path}")
        measured.append((path, match, *measure_frames(np.fromfile(path, dtype="<c8"))))
    quiet = [noise for _, match, _, noise, _ in measured if match[1] == "noise"]
    if not quiet:
        raise ValueError("no noise-only recordings to set the interference baseline")
    limit = np.median(np.concatenate(quiet)) + INTERFERENCE_DB
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        for path, match, tone, noise, snr in measured:
            signal = match[1] == "sig"
            for i in range(len(noise)):
                writer.writerow((path.parent.name, path.name, match[2] or "", match[3], i, int(signal),
                                 _text(tone[i]) if signal else "", _text(noise[i]),
                                 _text(snr[i]) if signal else "", int(noise[i] > limit)))
            count += len(noise)
    return count


def main() -> None:
    """Label a capture folder from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new file")
    print(f"{label_folder(args.captures, args.output)} frames labelled -> {args.output}")


if __name__ == "__main__":
    main()
