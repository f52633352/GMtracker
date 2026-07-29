# Stage 38 Old-Device MOT17 Rerun

Stage 38 checks whether the original device can rerun the MOT17 full-fidelity
Stage36B/37B path and compare against the new-device reference metrics.

The runner is intentionally conservative. If the old device lacks the actual
retained-association emitter or calibration runner needed to generate fresh MOT
metrics, it writes blocked artifacts instead of fabricating a rerun.

