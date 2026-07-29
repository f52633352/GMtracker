import os
from typing import Dict, List

from experiments.fgap_stage12.full_fidelity_fapmatcher_common import bool_path, read_json
from experiments.fgap_stage12.result_classifier import (
    AVAILABLE_EXTERNAL_BASELINE,
    CONTROLLED_SUBSET_REPRODUCED,
    MINI_PROXY_ONLY,
    NOT_REPRODUCED,
    ReproductionStatus,
)


def audit_reproduction_gate(args) -> List[Dict[str, object]]:
    stage9 = read_json(os.path.join(args.stage9_dir, "stage9_reproduction_dashboard.json"), {})
    stage10 = read_json(os.path.join("outputs", "fgap_stage10_original_baseline_reproduction", "stage10_dashboard.json"), {})

    mot = ReproductionStatus(
        task="MOT17",
        status=CONTROLLED_SUBSET_REPRODUCED if stage9.get("mot_original_checkpoint_available") else NOT_REPRODUCED,
        baseline_method="GMTracker / full graph matching controlled adapter",
        local_code_available=bool_path(os.path.join(args.repo_root, "GMMOT", "gmatching.py")),
        local_checkpoint_available=bool(stage9.get("mot_original_checkpoint_available", False)),
        local_data_available=bool_path(args.mot_root),
        local_eval_available=bool_path(os.path.join(args.repo_root, "outputs", "fgap_stage3_tables", "table6_best_final_controlled_tracking.csv")),
        previous_result_category=stage9.get("mot_current_result_type", "controlled subset"),
        fapmatcher_attachable_to_same_baseline=True,
        notes="Controlled subset metrics exist; not an official public MOTChallenge reproduction.",
    )

    scannet_original = bool(stage10.get("scannet_original_baseline_reproduced", False))
    scannet = ReproductionStatus(
        task="ScanNet",
        status=AVAILABLE_EXTERNAL_BASELINE if not scannet_original and stage10.get("strongest_available_scannet_baseline") else NOT_REPRODUCED,
        baseline_method=stage10.get("strongest_available_scannet_baseline", "unavailable"),
        local_code_available=bool_path(args.superglue_root),
        local_checkpoint_available=bool(stage10.get("scannet_original_checkpoint_available", False)),
        local_data_available=bool_path(args.scannet_pair_list) and bool_path(args.scannet_superglue_npz),
        local_eval_available=bool_path(os.path.join(args.stage8ij_dir, "stage8i_c_convention_search", "best_convention.json")),
        previous_result_category="SuperGlue-backed local valid-pair baseline; original GMatcher not reproduced",
        fapmatcher_attachable_to_same_baseline=bool_path(args.stage11d_dir),
        notes="Original ScanNet GMatcher/QuadTree assets are absent; only SuperGlue-backed integration can be reported.",
    )
    if scannet_original:
        scannet.status = "ORIGINAL_REPRODUCED"

    threed = ReproductionStatus(
        task="3DMatch",
        status=MINI_PROXY_ONLY,
        baseline_method="3DMatch-mini descriptor / GeoTransformer reference table",
        local_code_available=bool_path(args.threedmatch_root) or bool_path(os.path.join(args.repo_root, "outputs", "fgap_stage6g_3dmatch_paper_metrics")),
        local_checkpoint_available=bool(stage9.get("threedmatch_original_checkpoint_available", False)),
        local_data_available=bool(stage9.get("threedmatch_full_data_available", False)),
        local_eval_available=bool_path(os.path.join(args.repo_root, "outputs", "fgap_stage6g_3dmatch_paper_metrics", "summary_3dmatch_paper_metrics.csv")),
        previous_result_category=stage9.get("threedmatch_current_result_type", "mini proxy"),
        fapmatcher_attachable_to_same_baseline=False,
        notes="Exact PIR/full benchmark unavailable locally; only PIR_proxy mini results are present.",
    )
    return [mot.as_dict(), scannet.as_dict(), threed.as_dict()]


def gate_markdown(rows: List[Dict[str, object]]) -> str:
    lines = ["# Stage 12 Reproduction Gate", ""]
    for row in rows:
        lines.append(f"## {row['task']}")
        lines.append(f"- status: {row['status']}")
        lines.append(f"- baseline: {row['baseline_method']}")
        lines.append(f"- code available: {row['local_code_available']}")
        lines.append(f"- checkpoint available: {row['local_checkpoint_available']}")
        lines.append(f"- data available: {row['local_data_available']}")
        lines.append(f"- eval available: {row['local_eval_available']}")
        lines.append(f"- attachable: {row['fapmatcher_attachable_to_same_baseline']}")
        lines.append(f"- notes: {row['notes']}")
        lines.append("")
    return "\n".join(lines)
