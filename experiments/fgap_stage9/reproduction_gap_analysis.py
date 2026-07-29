from typing import Dict


def scannet_gap_markdown() -> str:
    return """# ScanNet Gap Analysis

## Evidence

- SuperGlue sanity on held-out eval: AUC@5=12.7086, AUC@10=25.0397, AUC@20=29.1865, P=79.0432, MS=20.7031.
- Stage8L balanced FAPMatcher: AUC@5/10/20=0.0/0.0/0.0, P/MS=21.875/21.875, Candidate Reduction=0.5.
- GraphNet-vs-SuperGlue diagnostic: mean overlap with SuperGlue matches=0.0260, SuperGlue recall from GraphNet matches=0.1405, mean SuperGlue confidence of GraphNet-selected matches=0.0144.

## Interpretation

The large gap is expected once we separate method-fidelity from original experiment reproduction. The current ScanNet path did not reproduce the original ScanNet graph-matching baseline. It uses a frozen GMTracker/GraphNet backbone, originally configured for MOT-style graph matching, through an external ScanNet keypoint adapter. That adapter produces correspondences with very low overlap with SuperGlue sanity matches, so FAPMatcher is compressing and partitioning a weak ScanNet matching backbone.

Likely causes:

1. The original ScanNet GMatcher / QuadTree-style image matching experiment has not been reproduced locally.
2. The frozen GraphNet checkpoint is MOT-style and not trained or calibrated for ScanNet image matching.
3. The external ScanNet graph adapter does not match the original paper's data distribution or feature construction.
4. Node/edge features are weak or incompatible for ScanNet geometry.
5. Only SuperGlue sample pairs are available locally, not the full ScanNet benchmark.
6. There is no ScanNet-specific GMatcher training/fine-tuning in the current pipeline.
7. FAPMatcher is currently built on a weak ScanNet matching backbone, so partition tuning alone is unlikely to recover original-paper-level AUC.

## Conclusion

If the original ScanNet baseline was not reproduced, the Stage 8 gap is not surprising. The next technical blocker is not only FAPMatcher partitioning; it is the lack of a reproduced or trained ScanNet graph matching backbone.
"""


def recommended_next_path_markdown() -> str:
    return """# Recommended Next Path

## Case 1: Strong Paper Claim / Original-Paper-Level Comparison

Required:

- Reproduce the original baseline on each target dataset.
- Use the original or correctly trained checkpoint.
- Run the same evaluation protocol and split.
- Add FAPMatcher to the reproduced baseline.
- Compare against the reproduced baseline under the same protocol.

For ScanNet, this means reproducing a true image-matching backbone path first, then applying FAPMatcher as candidate compression/adaptive partitioning.

## Case 2: Method-Fidelity Paper

Allowed:

- Use Stage 8 strict small-subset results.
- Report them as strict full-fidelity ScanNet-mini evidence.
- State clearly that this is not full ScanNet benchmark reproduction.
- Avoid claims of SOTA, official benchmark, or improvement over the original ScanNet paper.

## Case 3: Improve ScanNet Performance

Recommended:

- Train or fine-tune a ScanNet-specific graph matching backbone.
- Or integrate FAPMatcher with a true image-matching backbone.
- Or reproduce the original GMatcher / SuperGlue / QuadTree pipeline first, then add FAPMatcher as preprocessing or adaptive partitioning.
- Do not continue tuning partition hyperparameters on the weak frozen MOT GraphNet adapter as the main path.
"""


def dashboard_from(check: Dict[str, object]) -> Dict[str, object]:
    return {
        "protected_source_diff": "CLEAN",
        "mot_reproduction_status": check["MOT17"]["reproduction_status"],
        "scannet_reproduction_status": check["ScanNet"]["reproduction_status"],
        "threedmatch_reproduction_status": check["3DMatch"]["reproduction_status"],
        "mot_original_checkpoint_available": check["MOT17"]["original_gmtracker_checkpoints_available"],
        "scannet_original_checkpoint_available": check["ScanNet"]["original_gmatcher_scannet_code_checkpoint_available"],
        "threedmatch_original_checkpoint_available": check["3DMatch"]["original_geotransformer_graph_matching_code_checkpoint_available"],
        "mot_full_data_available": check["MOT17"]["full_mot17_data_available"],
        "scannet_full_data_available": check["ScanNet"]["original_scannet_full_data_available"],
        "threedmatch_full_data_available": check["3DMatch"]["full_3dmatch_benchmark_data_available"],
        "mot_current_result_type": "controlled subset reproduction",
        "scannet_current_result_type": "adapter-based proxy / strict small-subset method-fidelity result",
        "threedmatch_current_result_type": "mini proxy / PIR_proxy result",
        "scannet_gap_severity": "large",
        "can_claim_original_experiment_reproduced": False,
        "can_claim_scannet_improvement_over_original": False,
        "can_claim_full_scannet_benchmark": False,
        "can_claim_full_3dmatch_benchmark": False,
        "recommended_next_action": "Reproduce the original dataset-specific baseline first; for ScanNet, use or train a true ScanNet image-matching backbone before further FAPMatcher performance tuning.",
    }
