# Stage 12: Reproduction-First Full-Fidelity Correction

This stage enforces the distinction between:

- original dataset-specific reproduction;
- controlled subset reproduction;
- available external baseline integration;
- mini/proxy method-fidelity evidence.

The stage does not edit paper text and does not modify protected GMTracker source files.
It writes new classification and comparison outputs under
`outputs/fgap_stage12_reproduction_first/`.

## Main Rules

Baseline and FAPMatcher results are only compared as main evidence when they use the
same subset, metric protocol, and backbone family. If original baseline assets are
missing, the result is classified as external-baseline or mini/proxy evidence rather
than original-paper reproduction.

Full-fidelity FAPMatcher requires LLM/Student importance, diffusion node forgetting,
edge forgetting, measured clean-vs-forgotten sensitivity, sensitivity-weighted
partitioning, local matching, and no forbidden fallback.
