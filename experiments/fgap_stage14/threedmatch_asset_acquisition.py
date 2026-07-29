import os
from typing import Dict, List, Tuple

from experiments.fgap_stage14.external_asset_search import (
    candidate_repo,
    clone_repo,
    list_candidate_scripts,
    local_file_search,
    write_csv,
    write_text,
)


THREEDMATCH_TERMS = [
    "geotransformer",
    "GeoTransformer",
    "3dmatch",
    "3DMatch",
    "registration",
    "benchmark",
    "evaluate",
    "eval",
    "overlap",
    "superpoint",
    "checkpoint",
    "weights",
]


def public_3dmatch_candidates() -> List[Dict[str, object]]:
    return [
        candidate_repo("GeoTransformer", "https://github.com/qinzheng93/GeoTransformer.git", "3DMatch", 1, "official GeoTransformer baseline candidate for 3DMatch"),
        candidate_repo("FCGF", "https://github.com/chrischoy/FCGF.git", "3DMatch", 3, "reproducible 3DMatch registration baseline candidate"),
    ]


def acquire_3dmatch(args, out_dir: str) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    local_hits = local_file_search(args.threedmatch_roots, THREEDMATCH_TERMS)
    candidates = public_3dmatch_candidates()
    for row in candidates:
        row["clone_target"] = os.path.join("external", "threedmatch_baselines", str(row["name"]))
    write_csv(os.path.join(out_dir, "threedmatch_candidate_repos.csv"), candidates)
    cloned = [clone_repo(row, os.path.join(args.repo_root, "external", "threedmatch_baselines"), args.allow_code_clone) for row in candidates]
    for row in cloned:
        row.update(list_candidate_scripts(row.get("clone_target", "")))
    write_csv(os.path.join(out_dir, "threedmatch_cloned_repos.csv"), cloned)

    gt_ready = any(r["name"] == "GeoTransformer" and r["clone_status"] in {"cloned", "already_present"} for r in cloned)
    checkpoints = [h for h in local_hits if any(x in os.path.basename(h["path"]).lower() for x in ["checkpoint", "ckpt", "weight"]) and any(x in h["path"].lower() for x in ["geotransformer", "3dmatch", "registration"])]
    official_eval = [h for h in local_hits if any(x in os.path.basename(h["path"]).lower() for x in ["eval", "evaluate", "benchmark"]) and any(x in h["path"].lower() for x in ["3dmatch", "geotransformer", "registration"])]
    overlap = [h for h in local_hits if any(x in h["path"].lower() for x in ["overlap", "superpoint"]) and any(x in h["path"].lower() for x in ["3dmatch", "geotransformer", "registration"])]
    if gt_ready and checkpoints:
        status = "GEOTRANSFORMER_FOUND_WITH_CHECKPOINT"
    elif gt_ready:
        status = "GEOTRANSFORMER_CODE_FOUND_NO_CHECKPOINT"
    elif official_eval:
        status = "OFFICIAL_3DMATCH_EVAL_FOUND"
    elif local_hits:
        status = "MINI_PROXY_ONLY_REMAINS"
    else:
        status = "THREEDMATCH_BASELINE_ASSETS_STILL_MISSING"
    missing = []
    if not gt_ready:
        missing.append({"asset": "GeoTransformer code", "needed": "yes", "approval_required": "yes for clone"})
    if not checkpoints:
        missing.append({"asset": "GeoTransformer pretrained checkpoint", "needed": "yes", "approval_required": "yes for checkpoint download"})
    if not official_eval:
        missing.append({"asset": "official 3DMatch eval scripts", "needed": "yes", "approval_required": "possibly"})
    if not overlap:
        missing.append({"asset": "overlap labels for exact PIR", "needed": "yes for exact PIR", "approval_required": "yes if download needed"})
    write_csv(os.path.join(out_dir, "threedmatch_missing_checkpoints.csv"), missing)
    write_text(
        os.path.join(out_dir, "threedmatch_required_data.md"),
        "\n".join(
            [
                "# 3DMatch Required Data",
                "",
                "- Existing local data supports only mini/proxy evaluation.",
                "- Original 3DMatch reproduction requires GeoTransformer/original code, checkpoint, eval scripts, and overlap labels for exact PIR.",
                "- Full 3DMatch data and checkpoints should not be downloaded without explicit approval.",
                "",
            ]
        ),
    )
    report = {
        "status": status,
        "local_hit_count": len(local_hits),
        "geotransformer_code_ready": gt_ready,
        "checkpoint_found": bool(checkpoints),
        "official_eval_found": bool(official_eval),
        "exact_pir_labels_found": bool(overlap),
        "minimal_smoke_ready": bool(gt_ready and checkpoints and official_eval),
        "checkpoint_needed": not bool(checkpoints),
        "checkpoint_approval_needed": not bool(checkpoints),
        "dataset_approval_needed": not bool(overlap),
    }
    write_text(
        os.path.join(out_dir, "threedmatch_asset_acquisition_report.md"),
        "\n".join([f"- {k}: {v}" for k, v in report.items()]) + "\n",
    )
    return report, candidates, cloned, missing
