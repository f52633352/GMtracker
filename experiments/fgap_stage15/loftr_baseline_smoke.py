import importlib.util
import os
from typing import Dict, List


LOFTR_REQUIRED_IMPORTS = ["torch", "cv2", "numpy", "einops", "yacs", "kornia", "pytorch_lightning"]


def check_loftr_dependency(repo_path: str, checkpoint_path: str) -> Dict[str, object]:
    missing = [name for name in LOFTR_REQUIRED_IMPORTS if importlib.util.find_spec(name) is None]
    script = os.path.join(repo_path, "demo", "demo_loftr.py")
    checkpoint_ready = os.path.exists(checkpoint_path)
    return {
        "baseline": "LoFTR",
        "repo_path": repo_path,
        "checkpoint_path": checkpoint_path,
        "checkpoint_ready": checkpoint_ready,
        "dependency_ready": not missing,
        "missing_imports": ";".join(missing),
        "main_script": script,
        "main_script_exists": os.path.exists(script),
        "smoke_ready": checkpoint_ready and not missing and os.path.exists(script),
        "blocker": "" if checkpoint_ready and not missing and os.path.exists(script) else _blocker(checkpoint_ready, missing, os.path.exists(script)),
    }


def _blocker(checkpoint_ready: bool, missing: List[str], script_exists: bool) -> str:
    reasons = []
    if not checkpoint_ready:
        reasons.append("BLOCKED_MISSING_CHECKPOINT")
    if missing:
        reasons.append("BLOCKED_DEPENDENCY:" + ",".join(missing))
    if not script_exists:
        reasons.append("BLOCKED_SCRIPT_MISSING")
    return ";".join(reasons)


def run_loftr_smoke_if_ready(*args, **kwargs) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    dep = kwargs.get("dependency") or {}
    if not dep.get("smoke_ready"):
        return [], {
            "method": "LoFTR indoor baseline",
            "status": dep.get("blocker", "BLOCKED_NOT_READY"),
            "AUC@5": "NA",
            "AUC@10": "NA",
            "AUC@20": "NA",
            "P": "NA",
            "MS": "NA",
            "num_pairs": 0,
        }
    return [], {
        "method": "LoFTR indoor baseline",
        "status": "BLOCKED_RUNNER_NOT_IMPLEMENTED_FOR_OFFICIAL_REPO_LAYOUT",
        "AUC@5": "NA",
        "AUC@10": "NA",
        "AUC@20": "NA",
        "P": "NA",
        "MS": "NA",
        "num_pairs": 0,
    }
