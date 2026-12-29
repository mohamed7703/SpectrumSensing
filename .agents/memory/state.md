# Project State — Scientific recovery
> Last Updated: 2026-12-29 (Africa/Cairo)

## Current status

Combined dataset plan, 2026-12-29: `docs/presentations/new-dataset-plan/index.html` proposes injecting clean RadioML frames into our own empty-air recording instead of pooling files. `notebooks/kaggle_radioml_extract.ipynb` copies 112,896 RadioML frames (+28/+30 dB) on Kaggle; the user ran it on 2026-12-29 and placed the 462 MB extract in ignored `data/raw/radioml_clean/` (sha256 and labels verified; CC BY-NC-SA 4.0). The full RadioML file was not downloaded. Its signals all sit at band centre, on top of our receiver's DC line, so the mix must shift each one in frequency. Sensing dataset v1 was built the same day in ignored `data/processed/sensing_dataset_v1/` (236,573 slices, 984 MB) from `experiments/configs/sensing_dataset_v1.yaml`; a second build was byte-identical. Contents, checks, scores and limits: `docs/datasets/sensing_dataset_v1.md`. Project playbook to 2026-12-29: `docs/playbook/project-playbook.pdf`, made from the `.md` beside it. Visual project tracker: `docs/presentations/project-tracker/index.html`. After each milestone, and when a long job starts or ends, update the JSON in its `progress` script (`updated`, `now`, `headline`, `steps`, `checks`, `needs`); open copies refresh themselves. The empty-air recording's settings (915 MHz, 1 MS/s, 10 dB) are reported in `results/calibration/usrp-ambient-20261121/README.md`, not stored in the file. Training pipeline, 2026-12-30: `docs/TRAIN_STEP_BY_STEP.md` guides a partner who holds the raw data through `scripts/check_dataset_files.py`, `extract_radioml_clean.py`, `train_sensing_cnn.py` and `score_sensing_cnn.py`; settings in `experiments/configs/sensing_cnn_v1.yaml`, scores to beat in `results/sensing_dataset_v1/reference_scores.json`. Only small trials were run here, never the full training. Still open: the full training over seeds 1 to 3; a third empty-air setup; a second copy of the finished dataset.

Physical capture labelling, 2026-12-27: 59 recordings of a 915 MHz tone (gain 30, 2,000,000 complex64 samples each) are in ignored `data/raw/2026-12-05_915MHz_sweep/`. The user confirmed they were made over antennas, so generator dBm is not a valid SNR label. `scripts/label_capture_snr.py` labels each 1024-sample frame with its own SNR; output is ignored `data/processed/2026-12-05_915MHz_sweep/frame_snr.csv` (115,227 frames, 5,859 noise-only). Checked with known tones added to the real noise recordings: accurate from -15 dB up, biased high below. The `interference` column marks another transmitter below the recorded band, mainly in the -35 dBm repeats. The 1 MS/s sample rate is inferred, not logged. Split by recording, never by frame. The planned 2.4 GHz off/on session (R004) is still not evidenced.

Fork review checkpoint, 2026-11-08: created `Mohamedhassan268/SpectrumSensing` and published `codex/egm-code-review` from upstream `0de36ae`. Google's Elephant-Goldfish bundle was checked out outside the repository at revision `e9e1f06`; two fresh-context Codebase Details reviewers completed a bounded pass. Nine residual findings remain open in R008; EGM-01 metric broadcasting and EGM-02 int16 overflow were independently executed. Current-machine Python 3.13.5 run: 319 passed, one TensorFlow-dependent module skipped; this does not replace historical native validation. Reports and transcripts: `docs/egm/`. No functional source changes, dataset downloads or new scientific experiments were made.

Pre-USRP study completed locally. See `docs/calibration/SUPERVISOR_BRIEF.md`. The deterministic frozen GAP INT8 ceiling at nominal gain and 0 dB was 69/100 at the 5% empirical Pfa limit. In the fresh five-model, 15-session benchmark, linear and ordinary calibration both detected 2121/3600 primary signals. Linear calibration produced 902/4500 false alarms at −1 dB gain. Recommendation is to revise the rule and use the USRP-2920 handoff for characterization. The closest IEEE edge study remains abstract-only in the literature review. Real captures are pending.

The calibration research layout was applied locally on `codex/calibration-research-layout`. Nine YAML files and two PDFs were relocated and checked against Git. The draft calibration protocol, prior-work comparison, receiver walkthrough, experiment logs, manuscript folders and external tool reservation have explicit locations. The six project skills validate. The four technical skills now document verified mathematical conventions, reproducible network experiments, capture provenance, and independent INT8 calibration. The root `AGENTS.md` also links `calibration-novelty-review` and `manuscript-evidence`. All 325 software tests passed with 18 upstream deprecation warnings. The next research work is the full-text comparison and threshold feasibility sweep.

Main-branch refresh, 2026-11-08: the user authorized replacing and changing obsolete repository files. The current recovery version and presentation are being promoted to main through normal Git history. The root README now describes supported local evidence, known stress-test failures and the actual recovery commands; the superseded README is preserved as `docs/recovery/baseline-audit/LEGACY_README.md`. Historical experimental records stay available for provenance. Future repository-wide corrections are authorized within the research task; this permission does not itself request a dataset download.

GitHub publication checkpoint: user explicitly authorized commit and push to `mohamed7703/SpectrumSensing`. Target branch is `codex/scientific-validation-recovery`; origin resolves to the requested repository. Pre-push validation on 2026-11-08 passed all 325 tests (18 upstream deprecation warnings). The eight-slide offline Framer Motion/SVG presentation and its editable source are packaged under `docs/presentations/research-validation-progress`. Initial audit documents are copied under `docs/recovery/baseline-audit`; scientific result records remain immutable. Local environments, dependency caches, raw data and large ignored checkpoint binaries are excluded. No RadioML download occurred.

User authorized execution of the recovery/validation plan and requested progress updates. Work is on `codex/scientific-validation-recovery`, based on `cba90a1522c3f4a8b3f839b1750a370713f61a50`. Do not overwrite historical reports, figures, experiment logs or model exports. Audit and regression transcripts are in `S:/Projects/SpectrumSensing-audit-2026-11-05`.

R001 completed: exact tie-preserving ROC/AUC shared across math/benchmark/training, interpolated EER, input validation, NaN for absent-class rates/AUC, exact binomial intervals. Audit regressions failed 32/41 before correction. Afterwards: 77 targeted checks and 258 full-suite cases passed. `results/recovery/R001-exact-metrics.json` recalculates frozen energy AUC=0.50390625 and feature-head AUC=0.9956597222; this is not trained-neural validation.

R002 completed for narrow implementation scope: corrected pre/post-channel SNR, fixed-energy versus Gaussian H1 laws, conservative sufficient sample bound, fixed mock receiver gain, independent H0 calibration, oversized ring-buffer safety, continuous packet overlap and completion/horizon accounting. Full suite at that milestone: 298 passed. `results/recovery/R002-foundations.json` records 300/300 +10 dB mock detections and 49/3000 independent H0 false alarms, with exact intervals. This is not physical-device or real-time validation.

R003 completed for native local computation/validation: actual Keras SGD/gradients/checkpoints and executable FP32/FP16/INT8 exports run for three CNN graphs. BatchNorm actual count is 23,073, differing from paper 23,201 and historical metadata 23,009. The old shared NumPy feature path is explicitly labelled as a separate baseline. Native smoke `results/recovery/R003b-native-smoke/record.json` is not a RadioML/paper benchmark. R005 finds GAP INT8 native-threshold transfer changes 80/600 decisions with Pfa 60/300; separate INT8 calibration lowers 0 dB Pd from 97/100 native to 69/100. +1 dB common gain raises native GAP Pfa from 5/300 to 170/300. These are genuine synthetic counterexamples, not falsification of the original paper.

Final local suite: 325 passed, 18 upstream Keras/NumPy deprecation warnings. R006 verifies 97 protected historical files and 9 original local assets unchanged, 9 export hashes, and nonzero finite BCE gradients through both convolution kernels in each native checkpoint (without weight decay in the probe loss). R007 independently replays counts and pairwise AUC for 25 stored conditions. Original local GAP can execute via explicit in-memory removal of only null quantization metadata; all 422,209 parameter/state values match original HDF5 bitwise. Report: `docs/recovery/RECOVERY_PROGRESS.md`; claim ledger updated. Remaining scientific evidence is backlog R004. Publication readiness remains unsupported; local recovery is not full independent reproduction.

User supplied dataset source https://www.kaggle.com/datasets/pinxau1000/radioml2018, then explicitly said WORK WITHOUT DOWNLOADING THE DATASET. No RadioML data was downloaded. Public metadata alone identifies version 2, main HDF5 file 21,449,148,312 bytes. Do not initiate dataset downloads. No local RadioML HDF5 found. Candidate Keras models/notebooks and a 206,631,216-byte file named usrppp_noise.dat exist under `S:/M folder/semster 9/grad. project`; inspection JSON preserves original hashes, source and load diagnostics. Capture format/RF ground truth/session provenance are not established. Python310 repo .venv now has TensorFlow 2.20.0, Keras 3.12.4 and sklearn 1.7.2; only a CPU is visible to TensorFlow. ONNX and physical-device validation remain unavailable.

## Historical pre-audit status below — superseded, not validation evidence

## Historical claim: ALL 4 PHASES COMPLETE (100%)
The complete Bottom-to-Top execution pipeline for AI-driven Cognitive Radio Spectrum Sensing per Abdelbaset et al. (Sensors 2024) and the deployment plan has been fully implemented, verified, benchmarked, and documented.

---

## Completed Phases Summary

### Phase 1: Mathematical Foundations (100% COMPLETE)
- [x] P1-001: Binary Hypothesis Testing ($\mathcal{H}_0$ vs $\mathcal{H}_1$)
- [x] P1-002: Energy Detection Test Statistics & Analytical Thresholds
- [x] P1-003: Detection Metrics, ROC Generation & AUC Optimization
- [x] P1-004: Wireless Channel Fading Models (Rayleigh, Rician, Nakagami-$m$)
- [x] P1-005: Thermal Noise & SNR Wall Analysis ($\text{SNR}_{\text{wall}} = -8.2\text{ dB}$)
- **Deliverables**: 56 unit tests, 5 experiment logs (`EXP-001`–`EXP-005`), 5 plots.

### Phase 2: Physical / SDR Layer (100% COMPLETE)
- [x] P2-001: Baseband DSP Transforms (FFT, Welch PSD, STFT Spectrogram, FIR Filters)
- [x] P2-002: I/Q Signal Preprocessing & Augmentation Pipeline
- [x] P2-003: Unified SDR Hardware Abstraction Layer (RTL-SDR, HackRF, PlutoSDR, LimeSDR, USRP, MockSDR)
- [x] P2-004: Real-time Streaming Buffers & Latency Profiling (mean $0.599\text{ ms} < 2.3\text{ ms}$ budget)
- **Deliverables**: 52 unit tests, 4 experiment logs (`EXP-006`–`EXP-009`), 4 plots.

### Phase 3: Network Simulation (100% COMPLETE)
- [x] P3-001: CRN Topology Builder, DES Engine & Traffic Generator
- [x] P3-002: Cognitive MAC Protocols (Pure ALOHA, Slotted ALOHA, ILA-CSMA with 0 PU collisions)
- [x] P3-003: Trace Parser & End-to-End Delay / PDR Analysis Pipeline
- [x] P3-004: Game-Theoretic Nash Equilibrium & Price of Anarchy Analysis
- **Deliverables**: 48 unit tests, 4 experiment logs (`EXP-010`–`EXP-013`), 4 plots.

### Phase 4: AI/ML Sensing & Edge Export (100% COMPLETE)
- [x] P4-001: RadioML 2018.01A Dataset Ingestion & Out-of-Core HDF5 Loader
- [x] P4-002: 1D-CNN Spectrum Sensing Architectures (Baseline 2M, BatchNorm 23K, GAP 15K params)
- [x] P4-003: Bi-GRU Recurrent Temporal Architecture (118K params, $94\ \mu\text{s}$ latency)
- [x] P4-004: Deep Learning Training Pipeline (BCE Loss, SGD Optimizer, Early Stopping, Checkpointing)
- [x] P4-005: Benchmark Evaluation Suite (Paper Figures 6 & 7, $\text{AUC} = 0.9955$, SNR wall breakthrough)
- [x] P4-006: Model Export & Edge Quantization Pipeline (NPZ, TFLite FP16/INT8, ONNX, $14.5\text{ KB}$ INT8 footprint)
- **Deliverables**: 49 unit tests, 6 experiment logs (`EXP-014`–`EXP-019`), 6 plots.

---

## USRP ambient calibration milestone, 24 November 2026

The corrected suite passed 331 tests. A full 231.970431 s generator-off USRP-2920 recording produced 197,236 held-out frames after setup and threshold calibration. INT8 triggered on 855 frames with 19,820 additional frames tied exactly at the cutoff. Twenty disjoint alternative calibration selections reproduced the INT8 cutoff. Independent labeled receiver sessions remain the next validation step. [Status and plan](../../docs/PROJECT_STATUS_AND_PLAN_2026-11-24.md)

## Historical verification summary
- **Total Test Suite**: **205 out of 205 unit tests passing** ($100\%$ green)
- **Experiment Logs**: 19 markdown logs (`results/logs/EXP-001` through `EXP-019`)
- **Verification Plots**: 19 publication-grade figures (`results/plots/`)
- **Remote Synchronization**: Synced with GitHub `mohamed7703/SpectrumSensing` (`main` branch)
