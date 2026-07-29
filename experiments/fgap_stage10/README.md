# Stage 10 Original Baseline Reproduction

Stage 10 is a reproduction-planning and baseline-anchor stage. It does not tune
the Stage 8 ScanNet adapter, does not edit Overleaf, and does not claim original
baseline reproduction unless original dataset-specific code, checkpoint, data,
and evaluation protocol are actually available.

For ScanNet, the stage first resolves original GMatcher/QuadTree-style assets.
If those assets are missing, it runs the strongest available legitimate local
baseline, currently SuperGlue sanity on recovered valid ScanNet-mini pairs, and
labels it as an external/local baseline rather than original GMatcher
reproduction.
