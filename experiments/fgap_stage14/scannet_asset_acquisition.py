import os
from typing import Dict, Iterable, List, Tuple

from experiments.fgap_stage14.external_asset_search import (
    candidate_repo,
    clone_repo,
    list_candidate_scripts,
    local_file_search,
    write_csv,
    write_text,
)


SCANNET_TERMS = [
    "gmatcher",
    "GMatcher",
    "quadtree",
    "QuadTree",
    "loftr",
    "LoFTR",
    "scannet",
    "ScanNet",
    "pose_auc",
    "match_pairs",
    "superglue",
    "SuperGlue",
]


def public_scannet_candidates() -> List[Dict[str, object]]:
    return [
        candidate_repo("SuperGluePretrainedNetwork", "https://github.com/magicleap/SuperGluePretrainedNetwork.git", "ScanNet", 3, "validated local external baseline family"),
        candidate_repo("LoFTR", "https://github.com/zju3dv/LoFTR.git", "ScanNet", 2, "reproducible ScanNet image matching baseline candidate"),
        candidate_repo("QuadTreeAttention", "https://github.com/Tangshitao/QuadtreeAttention.git", "ScanNet", 1, "QuadTree attention / LoFTR-family candidate"),
    ]


def acquire_scannet(args, out_dir: str) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    local_hits = local_file_search(args.scannet_roots, SCANNET_TERMS)
    candidates = public_scannet_candidates()
    for row in candidates:
        row["clone_target"] = os.path.join("external", "scannet_baselines", str(row["name"]))
    write_csv(os.path.join(out_dir, "scannet_candidate_repos.csv"), candidates)
    cloned = [clone_repo(row, os.path.join(args.repo_root, "external", "scannet_baselines"), args.allow_code_clone) for row in candidates]
    for row in cloned:
        row.update(list_candidate_scripts(row.get("clone_target", "")))
    write_csv(os.path.join(out_dir, "scannet_cloned_repos.csv"), cloned)

    original_hits = [h for h in local_hits if ("gmatcher" in h["path"].lower() or "quadtree" in h["path"].lower()) and "scannet" in h["path"].lower() and "\\outputs\\" not in h["path"].lower()]
    checkpoints = [h for h in local_hits if any(x in os.path.basename(h["path"]).lower() for x in ["checkpoint", "ckpt", "weight"]) and any(x in h["path"].lower() for x in ["gmatcher", "quadtree", "scannet"])]
    external_ready = any(r["clone_status"] in {"cloned", "already_present"} for r in cloned)
    if original_hits and checkpoints:
        status = "ORIGINAL_SCANNET_GMATCHER_FOUND"
    elif original_hits:
        status = "ORIGINAL_SCANNET_CODE_FOUND_NO_CHECKPOINT"
    elif external_ready:
        status = "REPRODUCIBLE_EXTERNAL_SCANNET_BASELINE_FOUND"
    elif any("SuperGluePretrainedNetwork" in h["path"] for h in local_hits):
        status = "ONLY_SUPERGLUE_AVAILABLE"
    else:
        status = "SCANNET_BASELINE_ASSETS_STILL_MISSING"
    missing = []
    if status != "ORIGINAL_SCANNET_GMATCHER_FOUND":
        missing.append({"asset": "original ScanNet GMatcher/QuadTree code/checkpoint", "needed": "yes", "approval_required": "yes for clone/download"})
    if not checkpoints:
        missing.append({"asset": "ScanNet baseline checkpoint", "needed": "yes for original reproduction", "approval_required": "yes if download needed"})
    write_csv(os.path.join(out_dir, "scannet_missing_checkpoints.csv"), missing)
    write_text(
        os.path.join(out_dir, "scannet_required_data.md"),
        "\n".join(
            [
                "# ScanNet Required Data",
                "",
                "- Existing local valid-pair ScanNet-mini data can run SuperGlue-style smoke tests.",
                "- Original ScanNet GMatcher/QuadTree reproduction still requires its code, checkpoint, and matching protocol.",
                "- Full ScanNet data should not be downloaded without explicit approval.",
                "",
            ]
        ),
    )
    report = {
        "status": status,
        "local_hit_count": len(local_hits),
        "original_hits_count": len(original_hits),
        "checkpoint_found": bool(checkpoints),
        "external_ready": external_ready,
        "minimal_smoke_ready": bool(external_ready),
        "checkpoint_needed": status != "ORIGINAL_SCANNET_GMATCHER_FOUND",
        "checkpoint_approval_needed": status != "ORIGINAL_SCANNET_GMATCHER_FOUND",
        "dataset_approval_needed": False,
    }
    write_text(
        os.path.join(out_dir, "scannet_asset_acquisition_report.md"),
        "\n".join([f"- {k}: {v}" for k, v in report.items()]) + "\n",
    )
    return report, candidates, cloned, missing
