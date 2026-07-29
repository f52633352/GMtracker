# Revision Notes

## Purpose

This package rewrites Chapter 3 and Chapter 4 into a cleaner submission-style draft. It is separate from the earlier `overleaf_fapmatcher/` package.

## Source Outputs Used

- `outputs/fgap_final_freeze_v2/final_dashboard.json`
- `outputs/fgap_final_freeze_v2/final_key_results.csv`
- `outputs/fgap_final_freeze_v2/final_limitations.csv`
- `outputs/fgap_final_freeze_v2/final_safe_claims.md`
- `outputs/fgap_paper_metric_aligned/mot_paper_metrics.csv`
- `outputs/fgap_paper_metric_aligned/scannet_paper_metrics.csv`
- `outputs/fgap_paper_metric_aligned/threedmatch_paper_metrics.csv`
- `outputs/fgap_paper_metric_aligned/combined_paper_metric_summary.csv`
- `outputs/fgap_stage7b_llm_distillation/student_val_metrics.csv`
- `outputs/fgap_stage7b_llm_distillation/student_guided_method_results.csv`
- `outputs/fgap_stage7cd_edge_patch/stage7e_combined_comparison.csv`
- `outputs/fgap_stage7e_edge_patch_calibration/final_calibrated_comparison.csv`
- `outputs/fgap_stage4e_scannet_descriptor_ablation/ablation_results.csv`
- `outputs/fgap_stage6_3dmatch_all/stage6_final_3dmatch_report.md`

## Missing / NA Metrics

- MOT HOTA, MT, and ML are unavailable in the current controlled evaluator.
- Paper-aligned MOT overall candidate reduction is NA in the frozen CSV; sequence-level reductions and Stage 2H/completed-six controlled summaries are used separately.
- Random Top-k in 3DMatch-mini does not include registration-style RRE/RTE/RR in the frozen table.
- Some ScanNet-mini AUC rows are NA because the ablation rows did not compute pose AUC.

## Wording Changes

- Removed internal-report phrasing such as chapter meta descriptions.
- Standardized method name as `FAPMatcher: Forgetting-guided Adaptive Pruning Matcher`.
- Framed LLM as a teacher prior over compact graph summaries, not a direct matcher.
- Framed Patch as overlap-aware candidate-mask correction, not visual patch generation.
- Reorganized Chapter 4 around the three main vision tasks: MOT17, ScanNet, and 3DMatch.
- Moved LLM compact-summary details out of Experimental Setup and kept them in the Method section.
- Moved student and patch details into Ablation Study instead of presenting the experiment as a distillation log.

## Claim Safety

The draft does not claim leaderboard results, full ScanNet evaluation, full 3DMatch evaluation, or superiority over GMTracker. Results are written as controlled/mini evaluations where necessary.
