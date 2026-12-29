# Bounded EGM code review — 8 November 2026

Reviewed source: `0de36aebe03aebbe720f2877b9c4277c45f999a8`, branch `codex/egm-code-review`, fork `Mohamedhassan268/SpectrumSensing`. Upstream: `mohamed7703/SpectrumSensing`.

Two fresh-context Codebase Details Goldfish reviewers completed one pass against `docs/recovery/RECOVERY_PROGRESS.md` and relevant source. Both read the bundled persona and re-implementation standard. The Elephant checked the returned findings and reproduced the metric broadcasting counterexample. No functional source was changed. All findings below remain open; this is not review convergence or scientific validation.

## Findings

| ID | Severity | Source | Finding and proposed resolution |
|---|---|---|---|
| EGM-01 | Major | `src/math_models/energy_detection.py:309` | Column labels broadcast against predictions. Three positive predictions and labels `[[0],[1],[1]]` return Pd=3 and Pfa=3. Use shared binary-input validation and reject invalid labels/shapes. Independently executed in this review. |
| EGM-02 | Major | `src/math_models/energy_detection.py:104` | Integer I/Q is squared before floating conversion; int16 I=200 yields -25,536 instead of 40,000. Independently executed in this review. Cast before arithmetic or reject unsupported dtypes. |
| EGM-03 | Major | `src/sdr_interface/stream_handler.py:248` | `stop()` discards a potentially live worker after a timed join; restart clears its shared stop event. Prevent restart until that worker exits and interrupt blocked reads safely. |
| EGM-04 | Major | `src/ns3_simulation/mac_ila_csma.py:108` | Carrier sensing uses occupied dictionary entries even at their end timestamp; callback order can cause false busy/drop decisions at zero overlap. Enforce half-open interval occupancy or completion priority. |
| EGM-05 | Major | `src/training/loss_functions.py:70` | Positive-class weighted BCE has an unweighted gradient and unweighted Keras conversion. With weight 3, y=1, p=.5 the gradient should be -1.5, not -.5. Align supported objective/gradient/conversion semantics. |
| EGM-06 | Major | `src/training/trainer.py:158,407` | Legacy feature trainer accepts best-weight restoration and announces it, but never captures/restores weights. Implement or remove the misleading option. Native Keras checkpoint restoration is a separate path. |
| EGM-07 | Major | `src/training/trainer.py:289` | Truthiness fallback discards explicit `weight_decay=0.0`, invalidating a no-decay control. Use `is None` and validate overrides. |
| EGM-08 | Major | `src/training/dataset_loader.py:187,276` | Generator accepts NOISE/H0 aliases in active modulation inputs and then labels those frames H1. Reject aliases there or define explicit hypothesis mapping. Recorded QPSK smoke runs avoid this input. |
| EGM-09 | Major | `configs/model_config.yaml:42` | Canonical YAML retains BatchNorm target 23,009 while executed count/report is 23,073. Update or label historical configuration and qualify the report's metadata agreement statement. |

## Scope and limits

Reviewers inspected training, model and preprocessing modules; detector/math, streaming and network event/accounting paths; related tests and configs; the README, current recovery report and project state. Neither reviewed every hardware driver, fading/game-theory path, historical experiment artifact or external paper. No dataset download, model training, device acquisition or full paper reproduction ran. Known INT8/gain sensitivity and missing dataset/hardware evidence remain in R004 rather than being presented as new bugs.

Reviewers were stateless with respect to the parent conversation (`fork_turns: "none"`), but project instruction exclusion was not independently probed. Review scope was deliberately limited to two reviewers and one pass; the full EGM review-loop gates were not invoked.

## Verification

The first Python 3.13.5 test attempt returned 307 passed, 1 skipped, 1 failed and 11 setup errors; the failure/errors were temporary-folder permission problems. A subsequent run redirects TEMP/TMP and pytest basetemp into ignored workspace outputs. Its transcript and JUnit record are retained alongside this report. This environment differs from the historical pinned Python 3.10 environment; TensorFlow-dependent coverage must be assessed from skip records, not assumed.

The corrected environment run completed: **319 passed, 1 module skipped in 10.11 seconds**. `tests/test_neural_recovery.py` was skipped because TensorFlow is not installed. Dependencies observed: NumPy 2.3.5, SciPy 1.16.3, pytest 9.0.2. This does not reproduce the historical 325-case native suite. See `2026-11-08-pytest.txt`, `2026-11-08-pytest.xml` and `2026-11-08-probes.txt`.
