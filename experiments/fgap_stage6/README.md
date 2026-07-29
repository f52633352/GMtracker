# FGAP Stage 6: Controlled 3DMatch-mini

This folder contains a controlled 3DMatch-mini pipeline for local FGAP experiments.
It is not a full 3DMatch benchmark and does not train GeoTransformer, SuperPoint,
SuperGlue, GMatcher, or GMTracker components.

Pipeline:

1. Stage 6A audits local 3DMatch-like data and prepared manifests.
2. Stage 6B builds small point-pair cases from available descriptors/keypoints or fallback point clouds.
3. Stage 6C runs mini matching/pruning with full, random top-k, affinity top-k, and sensitivity top-k masks.
4. Stage 6D runs a small ablation over max points, k, and probe budget.
5. Stage 6E optionally reports registration-style SVD transform metrics when GT transforms exist.
6. Stage 6F writes the final dashboard and report.
7. Stage 6G completes controlled 3DMatch paper-aligned metrics, including IR,
   FMR, RR/RRE/RTE, candidate reduction, retention, and PIR_proxy when exact
   official PIR labels are unavailable.

Default command:

```powershell
python experiments\fgap_stage6\run_stage6_3dmatch_all.py --search_roots D:\coding\C . data datasets external --max_pairs 10 --max_points 256 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 1 2 3 --probe_budget_values 4 8 --use_budgeted_sensitivity --probe_budget_nodes 8 --output_dir outputs\fgap_stage6_3dmatch_all
```

Stage 6G paper-metric completion:

```powershell
python experiments\fgap_stage6\run_stage6g_3dmatch_paper_metrics.py --stage6_output_dir outputs\fgap_stage6_3dmatch_all --pairs_manifest D:\coding\C\3dmatch_registration\pairs.jsonl --max_pairs 10 --max_points 256 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --tau_inlier 0.10 --tau_fmr 0.05 --tau_rre 15.0 --tau_rte 0.30 --output_dir outputs\fgap_stage6g_3dmatch_paper_metrics
```
