# Stage 8 Strict Full-Fidelity Small-Subset ScanNet

This stage is a strict method-fidelity gate for FAPMatcher on a very small
ScanNet-mini subset. Data scale may be reduced, but method components must not
be weakened.

Required full-fidelity chain:

1. Relaxed GraphNet score map capture from the frozen protected GraphNet path.
2. Tiny descriptor-space DDPM-style diffusion node forgetting.
3. ScanNet-specific LLM teacher labels from compact graph summaries only.
4. ScanNet-specific Student importance estimator.
5. Importance-guided forgetting probes.
6. Clean-vs-forgotten sensitivity from relaxed GraphNet outputs.
7. Sensitivity-weighted partitioning.
8. Local frozen GraphNet matching and aggregation.
9. ScanNet paper-style AUC@5/10/20, P, MS, and candidate reduction.

Strict blockers:

- Hard-assignment one-hot proxy sensitivity is not allowed in Stage 8.
- Descriptor top-k, SuperGlue filtering, random partition, greedy/Hungarian
  matching, and affinity-only partition cannot be reported as FAPMatcher.
- MOT-style Student checkpoints cannot be reused as ScanNet Student.
- Manifold replacement cannot be labeled as diffusion.
- LLM API calls require explicit approval before prompts are sent.

The runner writes `stage8_strict_dashboard.json` and sets
`can_call_full_fapmatcher_result` to true only if all strict components pass.
