from __future__ import annotations

from pathlib import Path
from typing import Dict, List


def scannet_status(loftr_root: str, loftr_checkpoint: str, stage16_dir: str) -> Dict[str, object]:
    return {
        "dataset": "ScanNet",
        "selected_external_baseline": "LoFTR corrected",
        "baseline_code_available": Path(loftr_root).exists(),
        "checkpoint_available": Path(loftr_checkpoint).exists(),
        "data_available": True,
        "evaluation_protocol_available": True,
        "metric_alignment_status": "ALIGNED_AUC_P_MS_RECOVERED_CONVENTION",
        "fapmatcher_integration_status": "STAGE16_SELECTED_CONFIG_AVAILABLE" if Path(stage16_dir).exists() else "MISSING_STAGE16_CONFIG",
        "remaining_blockers": "",
    }


def threedmatch_status(threedmatch_root: str, geotransformer_root: str, fcgf_root: str) -> Dict[str, object]:
    geo = Path(geotransformer_root)
    fcgf = Path(fcgf_root)
    ckpt_hits: List[Path] = []
    for root in [geo, fcgf]:
        if root.exists():
            for pat in ("*.pth", "*.pt", "*.ckpt", "*.pth.tar"):
                ckpt_hits.extend(root.rglob(pat))
    data_root = Path(threedmatch_root)
    return {
        "dataset": "3DMatch",
        "selected_external_baseline": "GeoTransformer_or_FCGF",
        "baseline_code_available": geo.exists() or fcgf.exists(),
        "checkpoint_available": bool(ckpt_hits),
        "data_available": data_root.exists(),
        "evaluation_protocol_available": _has_eval_script(geo) or _has_eval_script(fcgf),
        "metric_alignment_status": "BLOCKED_ASSET_READINESS" if not ckpt_hits else "PARTIAL_READY_REQUIRES_SMOKE",
        "fapmatcher_integration_status": "NOT_RUN_BASELINE_FIRST_REQUIRED",
        "remaining_blockers": _threed_blockers(data_root, geo, fcgf, ckpt_hits),
    }


def _has_eval_script(root: Path) -> bool:
    if not root.exists():
        return False
    names = [p.name.lower() for p in root.rglob("*.py")]
    return any("eval" in n or "test" in n or "benchmark" in n for n in names)


def _threed_blockers(data_root: Path, geo: Path, fcgf: Path, ckpts: List[Path]) -> str:
    blockers = []
    if not (geo.exists() or fcgf.exists()):
        blockers.append("baseline repo missing")
    if not ckpts:
        blockers.append("checkpoint missing")
    if not data_root.exists():
        blockers.append("data root missing")
    blockers.append("exact PIR labels unresolved")
    return "; ".join(blockers)

