# Claim Safety Notes

## Safe claims

- FGAP exposes and validates original GraphNet graph-matching internals through a reusable GraphPack/debug interface.
- FGAP produces measurable node-level forgetting sensitivity under controlled perturbations.
- FGAP reduces candidate search space in graph matching.
- FGAP outperforms random pruning in strict masked pruning.
- FGAP is competitive with affinity-based pruning in controlled synthetic and pairwise settings.
- In controlled internal MOT-style evaluation, the best motion-aware FGAP strategy approximately preserves MOTA/IDF1 while reducing candidate candidates by about 33%.
- This is not an official MOTChallenge benchmark.

## Unsafe claims

- FGAP beats GMTracker on MOT17.
- FGAP improves official IDF1/MOTA.
- FGAP is SOTA.
- FGAP has been validated on the full official MOTChallenge benchmark.
- LLM/DDPM improves results.

## Stage 3B Claim Update

Safe: report the original four-sequence controlled result and the attempted seven-sequence extension as separate findings. Safe: state that MOT17-11 and MOT17-13 retained clean invariants and no NaN/Inf. Unsafe: claim stable tracking metrics on all seven MOT17 train labeled sequences, because MOT17-04 is runtime-blocked and MOT17-13 regresses.
