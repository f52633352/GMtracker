# Stage 15A: ScanNet Baseline Smoke

This stage inspects cloned ScanNet-related baselines and runs the smallest local
baseline-only smoke that is possible without new downloads.

It uses the selected three valid ScanNet-mini pairs and the recovered Stage 8I
metric convention. It does not tune FAPMatcher, download datasets/checkpoints,
train models, edit Overleaf, or modify protected GMTracker source files.

LoFTR and QuadTree/LoFTR baselines are run only if their required checkpoints are
already present locally. Otherwise they are marked blocked with the exact missing
asset class.
