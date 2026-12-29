# Sensing dataset v1: fact sheet

**Purpose:** teach and test a detector that answers one question: is this slice of radio busy or free?

**Built:** 2026-12-29 with `scripts/build_sensing_dataset.py` and `experiments/configs/sensing_dataset_v1.yaml`. The data is in `data/processed/sensing_dataset_v1/`, which git ignores (984 MB).

## What's inside

236,573 slices of 1,024 I/Q samples each.

| Part | Slices | Use it to | Where it comes from |
|---|---|---|---|
| `iq_learn.npy` | 135,168 | train | RadioML signals inside our own air |
| `iq_tune.npy` | 23,040 | choose settings, stop training | same, a later stretch of air |
| `iq_line.npy` | 23,040 | set the detector's line (free slices only) | same, a later stretch of air |
| `iq_exam.npy` | 44,544 | first exam | same, the last stretch of air |
| `iq_final.npy` | 10,781 | final exam, never for training | real December recordings over antennas, not mixed |

- The first four parts are half busy, half free. Each holds 24 kinds of signal at 16 strengths, from -20 to +10 dB in steps of 2, in equal numbers.
- The final exam has 4,931 busy slices (a plain tone, -15 to +10 dB) and 5,850 free ones.
- `labels.csv` has one row per slice. `manifest.json` holds the full recipe and a fingerprint of every file. `report.json` holds the checks and scores.

| Label column | Meaning |
|---|---|
| `part`, `row` | which file, and which slice in it |
| `busy` | 1 = a signal is present, 0 = free |
| `kind` | kind of signal |
| `snr_db` | signal power over all the power of the air in the same slice |
| `shift` | where the signal sits, in cycles per sample from the centre |
| `fade_db` | change in level across the slice |
| `air_file`, `air_slice` | the recording and slice it came from |
| `radioml_row` | the RadioML signal used, as a row of `radioml_clean_iq.npy` |

## How to use it

```python
import csv
import numpy as np

folder = "data/processed/sensing_dataset_v1"
iq = np.load(f"{folder}/iq_learn.npy", mmap_mode="r")   # (slices, 1024, 2), 16-bit receiver steps
with open(f"{folder}/labels.csv", encoding="utf8") as handle:
    busy = np.array([int(r["busy"]) for r in csv.DictReader(handle) if r["part"] == "learn"])
batch = iq[:256].astype(np.float32)
batch /= np.sqrt((batch**2).mean(axis=(1, 2), keepdims=True))  # remove the volume
```

- **Remove or vary the volume of each slice.** The December setup is about 8 dB louder, so a model that relies on volume will fail there.
- **Shuffle when training.** Slices are stored in the order they were recorded.
- **Set the line again for every new setup,** using that setup's own empty air.

## How it was made

1. The four-minute empty-air recording is cut into slices. Of every two neighbours, one stays free and one gets a signal, so both kinds share the same air.
2. A clean RadioML signal is moved to a random frequency, made to fade at a rate measured in our antenna recordings, and set to an exact strength.
3. It is added as if our receiver had heard both at once, then rounded to the receiver's steps. Free slices are the untouched recording.

## Checks

| Check | Result |
|---|---|
| The AI can't cheat | **Passed.** With signals too weak to notice (-40 dB), a model was right 50.5% of the time; 50% is guessing, and luck alone gives about ±0.8 points |
| Labels are true | **Passed.** Typical error under 0.03 dB; 95% are within 0.85 dB at -20 dB and 0.27 dB at -10 dB. Power that neither air nor signal explains: 0.14% at most |
| Nothing is used twice | **Passed.** No repeated slice, stretch of air or RadioML signal |
| It works on the real thing | **Passed for a plain tone.** See the scores below |
| Enough variety | **Not yet.** 24 kinds of signal, but mixed into one empty-air recording. We want at least three setups; we have two |
| Anyone can rebuild it | **Partly.** A second build gave identical files. The long recording's settings were reported by the lab, but aren't stored in the file |

## First scores

Each line is set for about 1% false alarms. The AI is a small, quick model on hand-made features, **not** the project's CNN. The focused detector is told where to listen and how wide.

| First exam: caught at | -20 | -16 | -14 | -12 | -10 | -8 | -6 | -4 | -2 | 0 dB | False alarms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Simple (loudness) | 1% | 1% | 2% | 2% | 3% | 6% | 12% | 32% | 81% | 100% | 0.8% |
| Focused (told where) | 4% | 23% | 47% | 81% | 94% | 98% | 99% | 100% | 100% | 100% | 1.0% |
| AI (told nothing) | 2% | 17% | 38% | 68% | 90% | 96% | 99% | 100% | 100% | 100% | 1.2% |

| Final exam: caught at | -15 to -10 | -10 to -5 | -5 to 0 | 0 to 10 dB | False alarms |
|---|---|---|---|---|---|
| Simple | 2% | 34% | 90% | 100% | 0.2 to 2.4% |
| Focused | 100% | 100% | 100% | 100% | 0.8 to 1.2% |
| AI | 93% | 100% | 100% | 100% | 0.9 to 1.2% |
| Recordings in the group | 3 | 5 | 11 | 20 to 26 | 3 |

With its line carried over from the mixed data instead of set again, the AI's false alarms on December's empty air were 24%.

## Limits

- **Reported settings:** the lab reported 915 MHz, 1 MS/s and 10 dB gain for the four-minute recording, with the antenna connected and the transmitter's output off ([details](../../results/calibration/usrp-ambient-20261121/README.md)). The file itself doesn't store them. December used 30 dB gain, and its 1 MS/s sample rate is inferred, not confirmed. A `manifest.json` made before 29 December's update still says "unknown"; the data is the same.
- **One empty-air recording** supplies all the mixed data, so the first exam shows how a detector does on that setup only.
- **The final exam is one kind of signal.** Its weakest group comes from three recordings, and December's empty air holds a very faint trace, most likely our own transmitter.
- **The receiver's own mark** at the centre holds about 28% of the empty-air power, and `snr_db` counts it as part of the air.
- **RadioML's history is unknown.** Neighbouring signals may share an origin, so each kind was split in whole stretches between parts. Its AM names "with carrier" and "without carrier" look nearly identical, so don't rely on them.
- **RadioML signals are used at their own sample rate,** so their widths don't match any particular real transmitter.

## Licence and credit

Built from RadioML 2018.01A by DeepSig ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); T. J. O'Shea, T. Roy and T. C. Clancy, "Over-the-Air Deep Learning Based Radio Signal Classification", 2018). Changes: only the +28 and +30 dB signals, moved in frequency, rescaled, faded and mixed into our recordings. Anything shared from the mixed parts must be non-commercial, credit DeepSig and carry the same licence.

## Rebuild and check

```powershell
python -m scripts.build_sensing_dataset --output data/processed/sensing_dataset_v1_rebuild
python -m scripts.check_sensing_dataset --dataset data/processed/sensing_dataset_v1_rebuild
```
