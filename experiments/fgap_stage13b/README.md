# Stage 13B: ScanNet and 3DMatch Baseline Recovery

This stage skips MOT17 by request and focuses only on recovering dataset-specific
baselines for ScanNet and 3DMatch.

It does not download repositories or checkpoints, does not call LLM APIs, does not
edit paper files, and does not modify protected GMTracker source files.

The outputs classify local assets into:

- original baseline available;
- code-only/no checkpoint;
- eval-only/partial;
- external baseline only;
- mini proxy only;
- missing.

If original assets are absent, the stage writes an acquisition/integration plan
instead of pretending that a reproduction exists.
