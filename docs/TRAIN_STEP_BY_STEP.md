# Train our network, step by step

This trains the project's own neural network on [our dataset](datasets/sensing_dataset_v1.md), then scores it. Run every command from the project's main folder, in order.

**You need:** Python 3.10, about 4 GB of free memory, and about 5 GB of free disk space on top of your RadioML file. A graphics card is optional.

## 1. Get the code

```
git clone -b feat/sensing-dataset-and-training https://github.com/Mohamedhassan268/SpectrumSensing.git
cd SpectrumSensing
```

## 2. Set up Python

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-recovery.txt
```

Linux, or Windows with WSL2:

```sh
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-recovery.txt
```

If PowerShell refuses to activate it, skip that line and type `.\.venv\Scripts\python.exe` wherever this guide says `python`.

**Graphics card:** TensorFlow 2.20 can't use one directly on Windows. The processor is enough. To use an NVIDIA card, work in Linux or WSL2 and also run `python -m pip install "tensorflow[and-cuda]==2.20.0"`.

## 3. Put the data in place

At any time, this shows what you have and prints the next command:

```
python -m scripts.check_dataset_files
```

**Short way:** if you can get the finished folder `sensing_dataset_v1` (984 MB) from the computer that built it, copy it to `data/processed/sensing_dataset_v1` and go to step 4.

**Long way:** build it yourself from the recordings and RadioML.

1. Copy our recordings into place. Give the folder you downloaded them to. The script finds the right 60 files, even though some names repeat. If they're in two folders, run it once for each.

   ```
   python -m scripts.check_dataset_files --copy-from "<folder with the recordings>"
   ```

2. Take the clean signals out of your RadioML file. It only reads that file.

   ```
   python -m scripts.extract_radioml_clean --source "<path to GOLD_XYZ_OSC.0001_1024.hdf5>"
   ```

3. Label the December recordings.

   ```
   python -m scripts.label_capture_snr --captures data/raw/2026-12-05_915MHz_sweep --output data/processed/2026-12-05_915MHz_sweep/frame_snr.csv
   ```

4. Build the dataset. This takes a few minutes.

   ```
   python -m scripts.build_sensing_dataset --output data/processed/sensing_dataset_v1
   ```

Then run the check again. It should say **The dataset is ready**. "Slightly different from ours" is fine too, but tell us.

## 4. Try it quickly

This takes a minute or two and only shows that everything works. Its scores don't count.

```
python -m scripts.train_sensing_cnn --quick
python -m scripts.score_sensing_cnn --run saved_models/checkpoints/sensing_cnn_v1/gap-seed1-quick
```

## 5. Train

```
python -m scripts.train_sensing_cnn
```

- It prints a line after every round, and an estimate of the total time after the first.
- We expect about 2 to 3 minutes per round on a laptop processor, so up to 2 hours. It stops early when it no longer improves.
- The best version so far is always saved, even if you stop it with Ctrl+C.

Then train it twice more from different random starts. One run could just be lucky.

```
python -m scripts.train_sensing_cnn --seed 2
python -m scripts.train_sensing_cnn --seed 3
```

To compare the paper's other two networks, add `--model batchnorm` or `--model baseline`.

## 6. Score

```
python -m scripts.score_sensing_cnn --run saved_models/checkpoints/sensing_cnn_v1/gap-seed1
```

Do the same for `gap-seed2` and `gap-seed3`. Each prints the network beside the detectors we already have. These are the scores to beat, at about 1% false alarms:

| | Simple (loudness) | Small AI | Focused (told where to listen) |
|---|---|---|---|
| First exam, signals at -10 dB | 3% | 90% | 94% |
| Final exam, weakest real signals | 2% | 93% | 100% |

**Don't change settings because of the exam scores.** Use only the "tune" results printed during training for that. Otherwise the exams stop being a fair test.

## 7. Send back

From each folder in `saved_models/checkpoints/sensing_cnn_v1/`, send `best.keras`, `run.json`, `progress.csv` and `scores.json`. They're small.

## If something goes wrong

| You see | Do this |
|---|---|
| `already exists` | That step was already done. Go on, or move the old folder away to redo it |
| `wrong: data/raw/...` in the check | That recording is damaged or incomplete. Delete it, download it again and repeat the copy step |
| `not in the expected order` or `isn't laid out like RadioML` | The RadioML file is another version. Send us the message |
| It stops with a memory error | Close other programs and run it again |

Our dataset contains RadioML signals (DeepSig, CC BY-NC-SA 4.0), so keep it non-commercial and don't post it publicly without that credit and licence.
