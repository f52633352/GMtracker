from __future__ import annotations

from typing import Dict, List


def smoke_decision(env_ready: bool, checkpoint_ready: bool, data_ready: bool, pair_count: int) -> Dict[str, object]:
    blockers: List[str] = []
    if not env_ready:
        blockers.append("BLOCKED_ENVIRONMENT")
    if not checkpoint_ready:
        blockers.append("BLOCKED_CHECKPOINT_LOAD")
    if pair_count <= 0:
        blockers.append("BLOCKED_DATA_FORMAT")
    if not data_ready:
        blockers.append("BLOCKED_DATA_FORMAT")
    return {
        "geotransformer_smoke_run": False,
        "can_run": not blockers,
        "blockers": sorted(set(blockers)),
        "metrics": {},
        "pir_proxy_used": False,
    }

