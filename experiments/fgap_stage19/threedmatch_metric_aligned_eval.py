from __future__ import annotations

from pathlib import Path
from typing import Dict, List


def collect_threedmatch_readiness(threedmatch_root: str, geotransformer_root: str, fcgf_root: str) -> tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    missing: List[Dict[str, object]] = []
    for name, root_s in [("GeoTransformer", geotransformer_root), ("FCGF", fcgf_root)]:
        root = Path(root_s)
        ckpts = []
        evals = []
        if root.exists():
            for pat in ("*.pth", "*.pt", "*.ckpt", "*.pth.tar"):
                ckpts.extend(root.rglob(pat))
            evals = [p for p in root.rglob("*.py") if any(tok in p.name.lower() for tok in ["eval", "test", "benchmark"])]
        row = {
            "baseline": name,
            "repo_exists": root.exists(),
            "checkpoint_exists": bool(ckpts),
            "checkpoint_paths": ";".join(str(p).replace("\\", "/") for p in ckpts[:10]),
            "eval_script_exists": bool(evals),
            "eval_script_paths": ";".join(str(p).replace("\\", "/") for p in evals[:20]),
            "data_root_exists": Path(threedmatch_root).exists(),
            "supports_PIR": "unknown",
            "supports_FMR": bool(evals),
            "supports_IR": bool(evals),
            "supports_RR": bool(evals),
            "supports_RRE": bool(evals),
            "supports_RTE": bool(evals),
            "exact_PIR_labels_exist": False,
            "status": "READY_FOR_MANUAL_SMOKE" if root.exists() and ckpts and evals and Path(threedmatch_root).exists() else "BLOCKED",
        }
        rows.append(row)
        if not row["repo_exists"]:
            missing.append({"baseline": name, "asset": "repo", "status": "missing"})
        if not row["checkpoint_exists"]:
            missing.append({"baseline": name, "asset": "checkpoint", "status": "missing_or_unresolved"})
        if not row["data_root_exists"]:
            missing.append({"baseline": name, "asset": "3DMatch data root", "status": "missing"})
        if not row["exact_PIR_labels_exist"]:
            missing.append({"baseline": name, "asset": "exact PIR labels", "status": "missing_or_unresolved"})
    return rows, missing

