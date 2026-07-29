# Stage 3C Runtime Bottleneck Summary

MOT17-04 runtime is dominated by repeated GraphNet/CVXPY calls from exact node-forgetting sensitivity. Exact sensitivity needs roughly one clean graph solve plus one perturbed graph solve per source and target node.

## Runs

- MOT17-04 exact 5f no-cache: 5 frames, 1128.32s, 63.40 GraphNet calls/frame, model loads=317, notes=exact_sensitivity
- MOT17-04 exact 5f cache: 5 frames, 1208.44s, 63.40 GraphNet calls/frame, model loads=1, notes=exact_sensitivity
- MOT17-04 exact 10f cache: 10 frames, 2608.16s, 71.10 GraphNet calls/frame, model loads=1, notes=exact_sensitivity
- MOT17-04 budgeted 30f cache: 30 frames, 698.45s, 9.67 GraphNet calls/frame, model loads=1, notes=approximate_budgeted_sensitivity

## Recommendation

Exact cached mode produced a 10-frame profile, but it is not practical: average frame time is above 60 seconds and the run exceeded the intended short diagnostic budget. Budgeted sensitivity is needed for longer MOT17-04 profiling, or MOT17-04 should remain excluded from exact controlled tracking tables until the solver path is accelerated.

Fastest completed run so far: `MOT17-04 budgeted 30f cache`.
