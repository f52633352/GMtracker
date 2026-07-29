# FAPMatcher / GMatcher-mini Method Fidelity

This folder enforces the intended FAPMatcher method direction:

Full FAPMatcher means:

1. offline LLM Teacher / Student importance prior,
2. importance-guided forgetting probe selection,
3. diffusion or counterfactual node forgetting for continuous embeddings,
4. edge drop/mask forgetting for graph structure,
5. measured clean-vs-forgotten matching distribution sensitivity,
6. sensitivity-weighted adaptive subgraph partitioning,
7. frozen original GMatcher / GMTracker local subgraph matching,
8. local match aggregation into a global assignment.

`node_importance_prior` and `edge_importance_prior` are not sensitivity. Importance is only the
probe-budget prior. `node_sensitivity` and `edge_sensitivity` must come from actual forgetting
distribution shifts.

## What Is Not Full FAPMatcher

- SuperGlue filtering is not Full FAPMatcher.
- Descriptor top-k is not Full FAPMatcher.
- Coordinate fallback is not Full FAPMatcher.
- Hungarian / greedy / nearest-neighbor matching is not a replacement for frozen GMatcher.
- Zero, mean, Gaussian noise, or random node masks are ablation-only and invalid as diffusion node
  forgetting in the full method.
- Top-k candidate pruning is not sensitivity-weighted adaptive subgraph partitioning.

These paths may be used only as ablations or support diagnostics and must be labeled
`INVALID_FOR_MAIN_RESULT` when strict method mode is active.

## Strict Audit

```powershell
python experiments\fgap_gmatcher_mini\run_method_fidelity_audit.py `
  --output_dir outputs\fgap_gmatcher_mini
```

## Strict Verification

```powershell
python experiments\fgap_gmatcher_mini\run_gmatcher_fapmatcher_scannet_mini.py `
  --max_pairs 10 `
  --max_keypoints 256 `
  --strict_method true `
  --allow_fallback false `
  --output_dir outputs\fgap_gmatcher_mini
```

If the full method components are unavailable, strict mode stops and reports the exact blocker. It
does not silently downgrade to SuperGlue-only filtering, descriptor top-k, coordinate fallback, or fake
GMatcher.

## Clean-vs-Forgotten Sensitivity Verification

```powershell
python experiments\fgap_gmatcher_mini\run_clean_vs_forgotten_sensitivity.py `
  --max_pairs 3 `
  --max_keypoints 64 `
  --node_probe_budget 4 `
  --edge_probe_budget 4 `
  --output_dir outputs\fgap_gmatcher_mini
```

This verification uses the frozen protected `GraphNet.forward` path with the external CPU SCS backend
shim. The shim only replaces the unavailable SCS GPU backend (`gpu=True`) with CPU SCS (`gpu=False`);
it is a faithful solver-backend substitution, not a fallback matcher.

The run keeps these variables separate:

- `node_importance_prior` / `edge_importance_prior`: prior scores used only for selecting forgetting
  probes.
- `node_sensitivity` / `edge_sensitivity`: measured clean-vs-forgotten output shifts from rerunning
  protected GraphNet after node or edge forgetting.

Current ScanNet verification status is partial because the Stage 7B Student was trained on MOT-style
features and is not safely applied to ScanNet graph features yet. The runner therefore labels its
probe-selection prior as `IMPORTANCE_PRIOR_ABLATION_ONLY_INVALID_FOR_FULL_METHOD`. Counterfactual node
forgetting is implemented with real descriptor-manifold replacement, not zero/mean/noise masking.
GraphNet does not expose a relaxed score map through the protected forward return, so sensitivity is
currently computed from a hard-assignment one-hot distribution proxy.

## Sensitivity-Weighted Partition Verification

```powershell
python experiments\fgap_gmatcher_mini\run_sensitivity_partition_verification.py `
  --max_pairs 3 `
  --max_keypoints 64 `
  --max_subgraph_size 8 `
  --output_dir outputs\fgap_gmatcher_mini
```

This step consumes measured `node_sensitivity.csv` and `edge_sensitivity.csv`. It must not use
`node_importance_prior`, `edge_importance_prior`, Student score, descriptor affinity, or SuperGlue
confidence as the partition score. The expected partition fields are:

- `sensitivity_source=hard_assignment_one_hot_proxy` while relaxed GraphNet distributions are not
  exposed.
- `partition_score_source=measured_node_edge_sensitivity`.
- `method=SensitivityPartition-Proxy`.

The verification runs protected GraphNet inside every partitioned local subgraph and aggregates local
matches. Successful proxy verification is not Full FAPMatcher; it only confirms that measured
sensitivity can drive adaptive partitioning, local frozen GraphNet matching, and aggregation without
fallback solvers.

## Output Validity

Valid for main result:

- only rows where `valid_for_main_result=true`,
- original solver is used,
- fallback solver is not used,
- diffusion node forgetting, edge forgetting, measured sensitivity, sensitivity partition, local
  GMatcher matching, and aggregation are active.

Ablation-only:

- Random Top-k,
- Affinity Top-k,
- FAPMatcher-pruning-ablation when partitioning or local GMatcher is missing.
