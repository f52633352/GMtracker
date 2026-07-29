# Stage 3 Results Digest

## Motivation

FGAP tests whether graph-matching internals from GMTracker can be exposed, perturbed, and pruned while preserving controlled association behavior.

## Experimental pipeline

Stage 1 validated GraphPack extraction, forgetting sensitivity, and synthetic strict pruning. Stage 2 moved from real pairwise MOT associations to oracle sequence dry-runs, tracking smoke tests, controlled MOT-style metrics, switch-regression diagnosis, and motion-aware mitigation.

## Main findings

- GraphPack extraction is stable and keeps original GMTracker source untouched.
- Forgetting probes produce non-constant node sensitivity.
- Sensitivity-guided pruning beats random pruning under strict masked pruning.
- Checkpoint-backed real pairwise and sequence dry-run tests remain numerically clean.
- Fixed tracking integration initially introduced switch regressions.
- Adaptive-k and risk expansion reduced but did not fully solve switch regressions.
- Motion-aware affinity union produced the best controlled internal tracking result.

## Final controlled result

The best Stage 2H strategy, `adaptive_k_affinity_motion_union`, achieved overall dMOTA = +0.0003, dIDF1 = -0.0010, dSwitches = -1, no fallback, no repair, clean invariants, and approximately 33% candidate reduction over the four-sequence controlled internal evaluation.

## Limitations

These are controlled internal MOT-style metrics using labeled GT feature files and an experimental tracker path. They are not official MOTChallenge benchmark results and should not be reported as such.

## Next possible step

A careful official-style integration can be attempted later, but only with explicit separation from the controlled internal claims reported here.

## Stage 3B Attempted Seven-Sequence Extension

The Stage 3B extension completed MOT17-11 and MOT17-13 but MOT17-04 was runtime-blocked even at 10 frames. The completed-six aggregate should be reported separately from the original four-sequence Stage 2H result. MOT17-13 shows a switch/IDF1 regression, so the paper-ready claim should remain cautious and subset-specific rather than upgraded to a complete seven-sequence stability claim.
