from __future__ import annotations

from typing import Dict, List


def geotransformer_smoke_decision(checkpoint_ready: bool, deps_ready: bool, pair_count: int, data_format_ready: bool) -> Dict[str, object]:
    blockers: List[str] = []
    if not checkpoint_ready:
        blockers.append("BLOCKED_CHECKPOINT_LOAD")
    if not deps_ready:
        blockers.append("BLOCKED_DEPENDENCY")
    if pair_count <= 0:
        blockers.append("BLOCKED_LOCAL_3DMATCH_PAIRS_NOT_FOUND")
    if not data_format_ready:
        blockers.append("BLOCKED_DATA_FORMAT")
    return {
        "smoke_run": False,
        "can_run_smoke": not blockers,
        "blockers": blockers,
        "traceback_summary": "",
    }

