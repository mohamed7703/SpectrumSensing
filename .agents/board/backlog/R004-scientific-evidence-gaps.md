# R004: Remaining scientific evidence and deployment gaps

Priority follows `docs/recovery/RECOVERY_PROGRESS.md`. Current local recovery stages are completed; do not claim publication readiness.

P0: INT8 sensing parity/output resolution, per-runtime independent calibration; data/capture units and source-group provenance; distinguish real paper evidence from smoke results. No RadioML download is authorized: user explicitly instructed work without downloading it.

P1: repeated-seed local robustness/control experiments; fair corrected network load/PU/channel comparisons and physical receiver criterion; paper protocol/architecture deviations and real test evidence when permitted local inputs exist.

P2: named-device ADC-to-decision timing, sample loss, memory/energy, real RF-idle/active labelled captures. CPU/mock evidence cannot establish these claims.

Planned for 2026-12-14: [USRP lab capture checklist](../../../docs/recovery/USRP_LAB_CAPTURE_CHECKLIST.md) and [GNU Radio capture flowgraph](../../../docs/recovery/usrp_24ghz_capture.grc). Capture evidence is pending. The session record should include raw I/Q, acquisition metadata, and checks of sample counts, signal visibility, and streaming errors.

GNU Radio Companion 3.10.12 generated the flowgraph's Python successfully. Hardware capture remains pending.

P3: separately validate optional GRU/game-theory extensions. Do not treat metadata-only legacy paths as neural evidence.
