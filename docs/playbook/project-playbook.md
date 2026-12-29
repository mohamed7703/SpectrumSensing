---
title: "Project playbook: teaching a radio to tell busy from free"
subtitle: "AI spectrum sensing, from the start to 29 December 2026"
---

This playbook covers the whole project so far: what we're building, what we did, what we found, what went wrong, the rules we now follow, and what comes next. It explains its own terms, so you can read it without any other file.

# 1. The project in one page

**The goal.** Radio space is crowded, but many channels are silent much of the time. A "cognitive radio" listens first and uses a channel only when it's free. Our detector has to answer one question about each short moment of radio: **is this channel busy or free?** The hard part is a signal weaker than the background noise.

**The starting point.** The project follows a published method: "Deep Learning-Based Spectrum Sensing for Cognitive Radio Applications" (Sensors 2024, 24, 7907). It uses a neural network instead of simply measuring loudness.

**Where we are on 29 December 2026:**

- The software is built, audited and repaired. All 379 automatic tests pass.
- We have our own radio recordings: 59 short ones and one long recording of empty air.
- We built our own dataset: **236,573 labelled slices**, with 24 kinds of signal hidden in real empty air at 16 strengths.
- A small, quick AI trained on it caught **93% of the weakest real signals** in our final exam. Judging by loudness alone caught 2%. That weakest group comes from only three recordings of one plain tone, so it's promising, not proof.

**What's next.** Train the project's own neural network on this dataset and compare it with those scores. After that, record more setups and more kinds of real signal.

**The main lesson so far.** Most of the work was making sure the AI learns the right thing. In a small trial, we simply pooled data from different equipment, and an AI told busy from free 100% of the time *even when there was no usable signal*. It had learned the equipment. Mixed properly, it could only guess (50%), as it should.

# 2. Words used in this playbook

| Word | Meaning |
|---|---|
| **Slice** | 1,024 radio samples, about a thousandth of a second. The detector judges one slice at a time |
| **Busy / free** | A signal is present / no signal is present |
| **Empty air** | A recording with no known signal in it. It still holds noise |
| **Strength (SNR, in dB)** | How strong the signal is compared with the noise. 0 dB means equal. Below 0 the signal is weaker than the noise: at -10 dB it has a tenth of the noise's power |
| **The line (threshold)** | The score above which a detector says "busy" |
| **False alarm** | Saying "busy" when the channel is free. We set each line for about 1 in 100 |
| **Caught (detection rate)** | The share of busy slices the detector calls busy |
| **Fading** | A signal's strength rising and falling as it travels between antennas |
| **Simple detector** | Measures total loudness only. Also called energy detection |
| **Focused detector** | Is told the signal's frequency and listens only there. It's a yardstick, because a real radio wouldn't be told |
| **Small AI** | A quick decision-tree model used to test the dataset. It is **not** the project's own network |
| **The project's own AI (CNN)** | The neural network from the published method. It hasn't been trained on this dataset yet |
| **RadioML** | A public collection of 24 kinds of radio signal (RadioML 2018.01A, by DeepSig) |
| **Setup** | One combination of receiver, frequency, gain, antenna and place |

# 3. Timeline

| When (2026) | What happened |
|---|---|
| 28 to 30 October | First version of the software in four parts: mathematics, radio input, network simulation and AI |
| 5 to 8 November | Audit and repair. Several early claims were withdrawn. 325 tests passed |
| 8 November | A second code review listed nine more problems, all still open |
| 21 November | The long empty-air recording was uploaded |
| 5 December | 59 short recordings around 915 MHz: 56 with our test signal and 3 without |
| 14 December | Two more recordings were made (a 2.4 GHz trial and a 433 MHz sweep). They have no notes and haven't been analysed |
| 27 December | Recordings checked, every moment labelled, first detectors compared, empty air studied, dataset planned |
| 29 December | RadioML signals extracted, dataset version 1 built and checked, first scores measured |

# 4. Stage 1: the software

**What was built.** Four connected parts: the mathematics of detection, radio input and signal processing, a simulation of radios sharing a channel, and the neural networks with their training code.

**What the audit found.** The first version was declared "100% complete" with 205 passing tests. The November audit showed that passing tests didn't prove the scientific claims. The clearest example: the "AI" score of 0.9955 came from a simple four-number formula, not from a trained neural network. Those early claims are kept for the record but no longer count as evidence.

**What was repaired.** Exact scoring, clear definitions of signal strength, separate data for setting the line, correct timing in the network simulation, and real training of three neural networks. Each network was run briefly on artificial signals to prove that it computes and saves correctly. That says nothing yet about how well it detects.

**Three warnings from that stage that still matter:**

- **Louder is not busier.** Raising the receiver's volume by just 1 dB pushed one network's false alarms from 1.7% to 56.7%, and the loudness detector's to 100%.
- **Shrinking a network changes it.** After compression for small devices, the same network's false alarms rose from 1.7% to 20% with the old line. A compressed network needs its own line and its own test.
- **The network simulation isn't proof of real-world performance.** It's a simplified model.

# 5. Stage 2: the recordings

**What we recorded.** On 5 December we sent a plain tone between antennas at about 915 MHz, with the receiver's gain at 30. There are 59 recordings of 2,000,000 samples each, about 2 seconds long. The transmitter was set to many different power levels.

**What we found:**

- **Transmitter power doesn't tell you received strength.** The signal travels over the air and fades. Ten repeats at one fixed setting had average levels up to 3.9 dB apart.
- **The signal fades inside single recordings.** In 18 of the 56 signal recordings it changed by more than 3 dB, and in the worst by about 16 dB. The receiver's noise stayed mostly steady, so the receiver wasn't the cause.
- **Someone else was transmitting nearby** during some recordings. Those moments are flagged.
- **Our "empty" recordings weren't fully empty.** All three hold a very faint trace at our own signal's frequency, most likely our transmitter leaking.

![One real recording. Time runs down and the dark line is our signal. It almost disappears partway through.](images/fading.png)

**What we did about it.** Instead of one label per recording, we measured the strength of every slice: **115,227 labels**. The fading, which looked like a problem, became useful because it gave us thousands of naturally weak moments.

| Strength of the clean signal slices | How many |
|---|---|
| Below -10 dB | 1,034 |
| -10 to 0 dB | 7,080 |
| 0 to 10 dB | 35,234 |
| 10 to 20 dB | 26,019 |
| Above 20 dB | 28,724 |

There are also 5,859 slices without our signal, 11,250 flagged for interference, and 27 too weak to measure. The 8,114 clean slices below 0 dB come from just 11 recordings. The measurement was tested with tones of known strength and is accurate down to -15 dB.

# 6. Stage 3: first detectors, and four minutes of nothing

**First comparison, on the December recordings.** With both lines set for about 1% false alarms:

| Signal strength | Simple (loudness) | Focused (told where to listen) |
|---|---|---|
| -15 to -12 dB | 2% | 100% |
| -12 to -9 dB | 1% | 100% |
| -9 to -6 dB | 27% | 100% |
| -6 to -3 dB | 66% | 100% |
| -3 to 0 dB | 99% | 100% |

Knowing where to listen beats listening harder. The AI's job is to get close to the focused detector *without* being told where the signal is.

**The long empty-air recording.** It holds about 226,500 slices, 39 times more empty air than we had. It lasts about four minutes if the sample rate is 1 million per second. We found no clear signals in it. It comes from a different setup, about 8 dB quieter than December. On this recording, with 1% allowed, the simple detector gave 1.3% false alarms and the focused one 1.0%.

# 7. Stage 4: building our own dataset

**Why we needed one.** Each source was missing something:

| Source | Many kinds of signal | Plenty of empty air | Our own receiver |
|---|---|---|---|
| RadioML | Yes, 24 kinds | No | No |
| December recordings | No, one plain tone | A little, with a faint leak | Yes |
| Long empty-air recording | No | Yes | Yes, we assume |
| **Our dataset** | **Yes** | **Yes** | **Yes** |

**Why we didn't just pool them.** An AI trained on pooled data learns which equipment made each recording. We saw this in a small trial that used computer-made stand-ins for RadioML. So we put the borrowed signals *inside* our own empty air. Then the signal is the only difference between busy and free.

**The recipe:**

1. Cut the long empty-air recording into slices. Of every two neighbours, one stays free and one gets a signal, so both kinds share the same air.
2. Take a clean RadioML signal. We extracted the 112,896 cleanest ones on Kaggle, 4,704 of each kind.
3. Move it to a random frequency, because every RadioML signal sits in the exact middle, where our receiver leaves its own mark.
4. Make it fade at a rate measured in our own antenna recordings.
5. Set it to an exact strength, from -20 to +10 dB.
6. Add it to the air and round it as our receiver would. Free slices are left untouched.

**What came out:**

| Part | Slices | Its job |
|---|---|---|
| Learn | 135,168 | Teach the AI |
| Tune | 23,040 | Decide when to stop teaching and which settings to use |
| Line | 23,040 | Set the detector's line, using the free slices only |
| First exam | 44,544 | Test on mixed signals from air the AI has never seen |
| Final exam | 10,781 | Test on real December recordings, never mixed and never used for teaching |

The first four parts are exactly half busy and half free. The final exam has 4,931 busy slices and 5,850 free ones.

![Real slices from the dataset. Blue frame: busy. Grey frame: free. The thin line in the middle of every slice is the receiver's own mark.](images/dataset-slices.png)

**The six checks:**

| Check | Result |
|---|---|
| The AI can't cheat | **Passed.** With signals too weak to notice, a model was right 50.5% of the time. Guessing gives 50% |
| Labels are true | **Passed.** 95% of strengths are within 0.85 dB at the weakest level, and closer at stronger ones |
| Nothing is used twice | **Passed.** No slice, stretch of air or RadioML signal is repeated |
| It works on real signals | **Passed for a plain tone only** |
| Anyone can rebuild it | **Partly.** A second build was identical. The long recording's settings were reported by the lab, but the file doesn't store them |
| Enough variety | **Not yet.** All mixed data uses one empty-air recording. We want at least three setups and have two |

# 8. The first scores

Each line is set for about 1% false alarms. The AI here is the small, quick one.

**First exam: mixed signals of 24 kinds.** Share of busy slices caught:

| Strength (dB) | Simple (loudness) | Small AI (told nothing) | Focused (told where to listen) |
|---|---|---|---|
| -20 | 1% | 2% | 4% |
| -16 | 1% | 17% | 23% |
| -14 | 2% | 38% | 47% |
| -12 | 2% | 68% | 81% |
| -10 | 3% | 90% | 94% |
| -8 | 6% | 96% | 98% |
| -6 | 12% | 99% | 99% |
| -4 | 32% | 100% | 100% |
| -2 | 81% | 100% | 100% |
| 0 | 100% | 100% | 100% |
| **False alarms** | 0.8% | 1.2% | 1.0% |

![First exam. The small AI, told nothing, stays close to the detector that is told where to listen. Loudness alone fails until the signal is almost as strong as the noise.](images/scores.png)

**Final exam: real signals over antennas.** Share of busy slices caught:

| Strength (dB) | Simple (loudness) | Small AI (told nothing) | Focused (told where to listen) | Recordings |
|---|---|---|---|---|
| -15 to -10 | 2% | 93% | 100% | 3 |
| -10 to -5 | 34% | 100% | 100% | 5 |
| -5 to 0 | 90% | 100% | 100% | 11 |
| 0 to 5 | 100% | 100% | 100% | 20 |
| 5 to 10 | 100% | 100% | 100% | 26 |
| **False alarms** | 0.2% to 2.4% | 0.9% to 1.2% | 0.8% to 1.2% | 3 |

**How to read these scores:**

- At -10 dB, where the signal has a tenth of the noise's power, the small AI caught 90% of mixed signals. Loudness caught 3%.
- The line must be set again for every setup. With the line carried over from the mixed data, the AI's false alarms on December's empty air jumped to 24%.
- The final exam contains one kind of signal, a plain tone, and its weakest group comes from three recordings.

# 9. The rules we now follow

1. **Label by measurement, never by the transmitter's setting.** Over antennas, the setting says little about what arrives.
2. **Never pool data from different equipment with different labels.** The AI will learn the equipment. Put signals into the same air instead.
3. **Always run the cheat test.** Make the signals too weak to notice. If a model still tells busy from free, the data is giving something away.
4. **Split by recording or by stretch of time, never by random slices.** Neighbouring slices are nearly identical, so a random split lets the AI remember instead of learn.
5. **Set the line again for every new setup,** using that setup's own empty air.
6. **Remove or vary the volume before training.** Setups differ in loudness, and loudness is not the answer.
7. **Turn the stored whole numbers into decimals before any calculation.** The project's older loudness code goes wrong with large whole numbers, a known open problem.
8. **Unplug the transmitter for empty air.** Turning it off probably wasn't enough.
9. **Write down frequency, sample rate, gain, antenna and time for every recording.** For our most useful recording, these came only from the lab's notes, because the file doesn't store them.
10. **Keep the final exam real and untouched.** Never teach with it or tune on it.
11. **Say what a score covers.** "93%" means little without "one plain tone, three recordings".
12. **Never overwrite originals.** Our scripts refuse to, and each dataset file has a fingerprint.

# 10. What we got wrong, and fixed

| What we believed | What was true | What changed |
|---|---|---|
| The software was "100% complete" and its AI scored 0.9955 | That score came from a simple formula, not a neural network | The claim was withdrawn and real training code was added |
| The recordings ran at 2 million samples per second | Almost certainly 1 million. It's worked out from the data, not confirmed | Recordings last about 2 seconds, not 1. Strengths weren't affected |
| The test tone sat 488 Hz from the centre | It's about 249,000 Hz from the centre | A worry about interference from the receiver was dropped |
| December's empty air was empty | It holds a very faint trace, most likely our transmitter | Later empty air must be recorded with it unplugged |
| The trial recipe was fair | It added a trace of hiss to busy slices only, louder than the weakest signals | The recipe was fixed before the real dataset was built. The trial's scores no longer count |

# 11. How to repeat the work

Run these from the project's main folder.

**A. Record a new setup**

1. Write down the frequency, sample rate, gain, antenna, place and time before you start.
2. Record a few minutes of empty air with the transmitter **unplugged**.
3. Without changing anything on the receiver, record the signals.
4. Repeat each recording at least three times, and check that the files open.
5. Back up the originals before processing anything.

**B. Label tone recordings slice by slice**

```
python -m scripts.label_capture_snr --captures <recordings folder> --output <new label file>
```

This script measures plain tones, and it only accepts file names like our December ones (`sig_915MHz_g30_gen-35dBm_r1.cfile`). A new setup needs a small change to it, and other kinds of signal need a different measurement.

**C. Build the dataset.** The recipe's settings are in `experiments/configs/sensing_dataset_v1.yaml`. The output folder must be new.

```
python -m scripts.build_sensing_dataset --output data/processed/<new folder>
```

**D. Check it and score the detectors**

```
python -m scripts.check_sensing_dataset --dataset data/processed/<new folder>
```

**E. Run all the automatic tests**

```
python -m pytest -q
```

On our computer, the build and the checks each took a few minutes.

# 12. What's proven and what isn't

**Well supported:**

- The dataset's labels are accurate, nothing is repeated, and it doesn't give the answer away.
- A detector's line doesn't carry over between setups.
- On our data, listening at the right frequency beats measuring loudness by a wide margin.

**Promising, but not proven:**

- An AI can find weak signals without being told where to look. So far this is shown on one empty-air setup, and on real recordings of one plain tone.

**Not shown yet:**

- How well the project's own neural network performs on this dataset.
- Detection of real signals other than a plain tone.
- Performance in a new place, or on a different receiver.
- Speed, power use or accuracy on a small device.
- That the published paper's results can be reproduced.

# 13. What comes next

| Step | Why | Done when |
|---|---|---|
| 1. Back up the data | The code is on GitHub, but the finished dataset is only on one computer | A second copy exists |
| 2. Confirm three settings | The lab reported 915 MHz, 1 million samples per second and a gain of 10 for the long recording, but the file doesn't store them | Whoever recorded it confirms them |
| 3. Train the project's own AI | It's the point of the project | It's scored on both exams beside the small AI, over several training runs |
| 4. Record a third setup | All mixed data uses one empty-air recording | New empty air and signals exist from the same session, with notes |
| 5. Record real signals that aren't plain tones | The final exam has only one kind of signal | The final exam includes several kinds |
| 6. Look at the 14 December files | They may already hold useful signals | We know what's in them |
| 7. Repair the nine open code problems | Two were proven to give wrong numbers | Each has a fix and a test |
| 8. Try a compressed version on a small device | That's where a real radio would run it | It has its own line and its own scores |

**Step 3 is ready to run.** The scripts and a step-by-step guide are in `docs/TRAIN_STEP_BY_STEP.md`. They have been tried on a small sample, but the full training hasn't been run yet. The scores to beat are 90% caught at -10 dB in the first exam and 93% for the weakest real signals.

# 14. Open questions

- Can whoever made the long empty-air recording confirm its reported settings: 915 MHz, 1 million samples per second, a gain of 10, antenna connected and transmitter output off?
- Was the December sample rate really 1 million per second?
- What caused two short rises of up to about 1 dB in the long recording's background?
- Which transmitter caused the interference in some December recordings?
- What do the four larger files hold? Two are labelled as noise at 9 and 11 dB, one is a 2.4 GHz trial and one is a 433 MHz sweep. None has been analysed.

# 15. Where everything is

| What | Where in the project folder |
|---|---|
| Live visual tracker | `docs/presentations/project-tracker/index.html` |
| Visual walkthrough of the recordings | `docs/presentations/captured-data-walkthrough/index.html` |
| Visual plan of the dataset (made before the build) | `docs/presentations/new-dataset-plan/index.html` |
| Dataset fact sheet | `docs/datasets/sensing_dataset_v1.md` |
| The dataset, with its labels, fingerprints and scores | `data/processed/sensing_dataset_v1/` |
| Original recordings and the RadioML extract | `data/raw/` |
| Recipe settings | `experiments/configs/sensing_dataset_v1.yaml` |
| Guide to training our own network | `docs/TRAIN_STEP_BY_STEP.md` |
| Labelling, building, checking, training and scoring scripts | `scripts/` |
| Notebook that extracts RadioML signals on Kaggle | `notebooks/kaggle_radioml_extract.ipynb` |
| November audit and repair report | `docs/recovery/RECOVERY_PROGRESS.md` |
| List of claims and how well each is supported | `docs/recovery/CLAIM_LEDGER.md` |
| The nine open code problems | `docs/egm/2026-11-08-code-review.md` |

**Sharing the dataset.** It contains RadioML signals, so it can only be shared for non-commercial use, with credit to DeepSig and under the same licence (CC BY-NC-SA 4.0).
