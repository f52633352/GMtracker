import importlib.util
import os
from typing import Dict, List


QUADTREE_REQUIRED_IMPORTS = ["torch", "cv2", "numpy", "einops", "yacs", "kornia", "pytorch_lightning"]


def check_quadtree_dependency(repo_path: str, checkpoint_path: str) -> Dict[str, object]:
    feature_root = os.path.join(repo_path, "FeatureMatching")
    missing = [name for name in QUADTREE_REQUIRED_IMPORTS if importlib.util.find_spec(name) is None]
    script = os.path.join(feature_root, "test_one_image_pair_sample.py")
    config = os.path.join(feature_root, "configs", "loftr", "indoor", "scannet", "loftr_ds_quadtree_eval.py")
    checkpoint_ready = os.path.exists(checkpoint_path)
    return {
        "baseline": "QuadTree/LoFTR",
        "repo_path": repo_path,
        "checkpoint_path": checkpoint_path,
        "checkpoint_ready": checkpoint_ready,
        "dependency_ready": not missing,
        "missing_imports": ";".join(missing),
        "main_script": script,
        "main_script_exists": os.path.exists(script),
        "config_path": config,
        "config_exists": os.path.exists(config),
        "smoke_ready": checkpoint_ready and not missing and os.path.exists(script) and os.path.exists(config),
        "blocker": "" if checkpoint_ready and not missing and os.path.exists(script) and os.path.exists(config) else _blocker(checkpoint_ready, missing, os.path.exists(script), os.path.exists(config)),
    }


def _blocker(checkpoint_ready: bool, missing: List[str], script_exists: bool, config_exists: bool) -> str:
    reasons = []
    if not checkpoint_ready:
        reasons.append("BLOCKED_MISSING_CHECKPOINT")
    if missing:
        reasons.append("BLOCKED_DEPENDENCY:" + ",".join(missing))
    if not script_exists:
        reasons.append("BLOCKED_SCRIPT_MISSING")
    if not config_exists:
        reasons.append("BLOCKED_CONFIG_MISSING")
    return ";".join(reasons)


def run_quadtree_smoke_if_ready(*args, **kwargs) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    dep = kwargs.get("dependency") or {}
    if not dep.get("smoke_ready"):
        return [], {
            "method": "QuadTree/LoFTR indoor baseline",
            "status": dep.get("blocker", "BLOCKED_NOT_READY"),
            "AUC@5": "NA",
            "AUC@10": "NA",
            "AUC@20": "NA",
            "P": "NA",
            "MS": "NA",
            "num_pairs": 0,
        }
    return [], {
        "method": "QuadTree/LoFTR indoor baseline",
        "status": "BLOCKED_RUNNER_NOT_IMPLEMENTED_FOR_OFFICIAL_REPO_LAYOUT",
        "AUC@5": "NA",
        "AUC@10": "NA",
        "AUC@20": "NA",
        "P": "NA",
        "MS": "NA",
        "num_pairs": 0,
    }
