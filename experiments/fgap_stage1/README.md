# Stage 1A GraphPack Debug Interface

This package exposes the original GMTracker inference graph-matching internals without changing the default tracker path.

Scope:

- Mirrors `GMMOT/gmatching.py::GraphNet.forward` for inference debugging.
- Captures enhanced source/target features, raw vertex affinity, solver affinity, edge/quadratic matrices, relaxed QP score map, greedy assignment, threshold flags, solver status, runtime, and metadata.
- Uses deterministic identity `cross_graph` weights with zero bias when no checkpoint is provided.
- Keeps reranking disabled by default for interpretable synthetic tests, with `--use_reranking` available to reproduce the original inference conversion from `Mp_before` to `Mp`.
- Does not implement forgetting, partitioning, LLM teacher, DDPM, training, or MOT experiments.

Quick smoke:

```bash
python experiments/fgap_stage1/run_stage1a_debug.py --quick
```

Optional checkpoint:

```bash
python experiments/fgap_stage1/run_stage1a_debug.py --quick --checkpoint_dir experiments/moving/params/0001/fold2
```

Outputs are written to `outputs/fgap_stage1a/`:

- `graphpacks/*.npz`
- `stage1a_summary.csv`
- `stage1a_summary.json`
- `README_results.md`

The direct debug adapter expects equal-size or source-larger-than-target inputs, matching the orientation used inside the original assignment wrapper. For MOT cases where detections outnumber tracks, the original wrapper swaps inputs before calling `GraphNet.forward`; Stage 1A synthetic smoke does not cover rectangular matching yet.

## Stage 1B Node Forgetting Probes

Stage 1B perturbs one source or target node feature at a time, reruns the Stage 1A debug adapter, and reports sensitivity from score-map and assignment changes. It does not prune candidates, partition graphs, train models, use MOT17 data, or add teacher/diffusion components.

Quick smoke:

```bash
python experiments/fgap_stage1/run_stage1b_forgetting.py --quick
```

Fuller synthetic run:

```bash
python experiments/fgap_stage1/run_stage1b_forgetting.py --modes easy ambiguous --n_values 4 6 --seeds 0 1 2 --operators mean_mask gaussian_noise zero_mask --output_dir outputs/fgap_stage1b
```

Stage 1B writes:

- `outputs/fgap_stage1b/baseline_summary.csv`
- `outputs/fgap_stage1b/node_sensitivity.csv`
- `outputs/fgap_stage1b/sensitivity_diagnostics.csv`
- `outputs/fgap_stage1b/stage1b_summary.json`
- `outputs/fgap_stage1b/README_results.md`

Perturbed GraphPacks are not saved by default. Use `--save_probe_graphpacks` to write them under `outputs/fgap_stage1b/probe_graphpacks/`.

## Stage 1C Candidate Pruning

Stage 1C uses Stage 1B node sensitivity scores to score source-target candidate pairs, prune the candidate graph, split it into bipartite connected components, and run local matching. Equal-size local components use the Stage 1A GraphNet debug adapter. Rectangular components are reported as Hungarian repair instead of being treated as original graph matching.

The fixed Stage 1C runner separates two evaluation modes:

- `partition_only`: retained candidate edges form connected components, but local graph matching is complete inside each component. The relevant retention metric is `gt_same_component_retention`.
- `strict_masked_pruning`: retained candidate edges are hard constraints. Final assignments must be subsets of the retained candidates. The relevant retention metric is `candidate_gt_pair_retention`.

Quick smoke:

```bash
python experiments/fgap_stage1/run_stage1c_pruning.py --quick
```

Fuller synthetic run:

```bash
python experiments/fgap_stage1/run_stage1c_pruning.py --modes easy ambiguous --n_values 4 6 --seeds 0 1 2 --operators mean_mask gaussian_noise --k_values 1 2 3 --methods full_gm random_topk affinity_topk sensitivity_topk --evaluation_modes partition_only strict_masked_pruning --output_dir outputs/fgap_stage1c_fix
```

Stage 1C writes:

- `outputs/fgap_stage1c_fix/pruning_results_fixed.csv`
- `outputs/fgap_stage1c_fix/component_details_fixed.csv`
- `outputs/fgap_stage1c_fix/invariant_checks.csv`
- `outputs/fgap_stage1c_fix/stage1c_fix_summary.json`
- `outputs/fgap_stage1c_fix/README_results.md`
