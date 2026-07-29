# Stage36B ID-Switch Diagnosis

GT is used here only for metric-level diagnosis, not for pruning or per-frame oracle config selection.
- Sequence diagnosis rows: `4`
- Pruning risk frames: `177`
- Removed high-confidence/motion/sensitivity candidates sampled: `0`

Main diagnosis: Stage36B reaches about 0.5 candidate reduction, but the retained density and removed-candidate audit show plausible identity-continuity loss points. Stage37B therefore searches lower reduction targets and stronger identity/motion protections.
