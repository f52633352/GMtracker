from __future__ import annotations

from pathlib import Path
from typing import Dict, List


def fcgf_smoke_readiness(root: str, checkpoint_paths: List[str], threedmatch_root: str, deps_ready: bool) -> Dict[str, object]:
    repo = Path(root)
    eval_scripts = [p for p in repo.rglob("*.py") if any(tok in p.name.lower() for tok in ["benchmark", "eval", "test"])] if repo.exists() else []
    ready = repo.exists() and bool(checkpoint_paths) and Path(threedmatch_root).exists() and deps_ready and bool(eval_scripts)
    return {
        "baseline": "FCGF",
        "smoke_run": False,
        "ready": ready,
        "reason": "ready but not executed by generic smoke wrapper" if ready else "missing checkpoint/dependency/data/eval readiness",
        "eval_script_candidates": ";".join(str(p).replace("\\", "/") for p in eval_scripts[:10]),
    }

