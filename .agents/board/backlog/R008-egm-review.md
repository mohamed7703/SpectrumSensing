# R008: EGM review and residual repairs

Owner: Codex for review; repair owner unassigned. Priority: P1. Status: review delivered; repairs open.

Dependencies: baseline `0de36ae`, current recovery report, EGM bundle revision `e9e1f06`. Output: `docs/egm/2026-11-08-code-review.md` and test records. Review completion evidence: two completed fresh-context reviewer reports and the independently executed EGM-01 counterexample.

This is the editable task source for the nine findings EGM-01 through EGM-09 in the report. All nine are open; none is repaired or accepted as risk. Prioritize EGM-01/02/08 data and measurement correctness, then worker/network lifecycle issues, then legacy training and metadata alignment. Preserve R004 and historical done tasks.

Acceptance for each repair: record source diff, a regression that fails on the reviewed baseline and passes after correction, relevant suite outcome and updated contracts. For EGM-03, exercise a blocked worker across stop/restart; for EGM-04, vary equal-time callback insertion order. Do not infer scientific validity from passing software tests.

EGM-01/02 have independently executed counterexamples in `docs/egm/2026-11-08-probes.txt`. Current test run: 319 passed, TensorFlow-dependent module skipped. Next ready action: repair EGM-01/02 together with shape/dtype regressions. Full environment reproduction remains separate until the pinned dependencies and native TensorFlow checks execute.
