from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage42_server_handoff.server_env_audit import default_layout


OFFICIAL_EXP = "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_md(path: Path, audit: Dict[str, object]) -> None:
    lines = [
        "# Stage42 Server Asset Audit",
        "",
        f"- GeoTransformer root: `{audit['paths']['geotransformer_root']}`",
        f"- 3DMatch root: `{audit['paths']['threedmatch_root']}`",
        f"- checkpoint: `{audit['paths']['checkpoint']}`",
        f"- official scripts ready: `{audit['official_scripts_ready']}`",
        f"- official 3DMatch layout ready: `{audit['official_3dmatch_layout_ready']}`",
        f"- checkpoint ready: `{audit['checkpoint_ready']}`",
        f"- status: `{audit['status']}`",
        "",
        "## Required Layout",
        "",
        "- `$GEOTRANSFORMER_ROOT/weights/geotransformer-3dmatch.pth.tar`",
        "- `$GEOTRANSFORMER_ROOT/data/3DMatch/metadata`",
        "- `$GEOTRANSFORMER_ROOT/data/3DMatch/data/test/**/*.pth`",
        "- `$GEOTRANSFORMER_ROOT/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/test.py`",
        "- `$GEOTRANSFORMER_ROOT/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/eval.py`",
        "",
        "## Blockers",
    ]
    lines.extend(f"- `{b}`" for b in audit["blockers"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_assets(output_root: Path, geotransformer_root: Path, threedmatch_root: Path) -> Dict[str, object]:
    exp = geotransformer_root / OFFICIAL_EXP
    config = exp / "config.py"
    test_py = exp / "test.py"
    eval_py = exp / "eval.py"
    checkpoint = geotransformer_root / "weights" / "geotransformer-3dmatch.pth.tar"
    metadata = threedmatch_root / "metadata"
    data_root = threedmatch_root / "data"
    test_pth_count = len(list(data_root.glob("test/**/*.pth"))) if data_root.exists() else 0
    official_scripts_ready = all(p.exists() for p in [config, test_py, eval_py])
    checkpoint_ready = checkpoint.exists()
    official_layout_ready = metadata.exists() and test_pth_count > 0
    blockers: List[str] = []
    if not geotransformer_root.exists():
        blockers.append("BLOCKED_GEOTRANSFORMER_ROOT_MISSING")
    if not official_scripts_ready:
        blockers.append("BLOCKED_GEOTRANSFORMER_OFFICIAL_SCRIPTS_MISSING")
    if not checkpoint_ready:
        blockers.append("BLOCKED_CHECKPOINT_MISSING")
    if not official_layout_ready:
        blockers.append("BLOCKED_OFFICIAL_3DMATCH_DATA_LAYOUT_MISSING")
    audit = {
        "paths": {
            "geotransformer_root": str(geotransformer_root),
            "official_experiment": str(exp),
            "config": str(config),
            "test_py": str(test_py),
            "eval_py": str(eval_py),
            "threedmatch_root": str(threedmatch_root),
            "checkpoint": str(checkpoint),
        },
        "exists": {
            "config": config.exists(),
            "test_py": test_py.exists(),
            "eval_py": eval_py.exists(),
            "metadata": metadata.exists(),
            "data_root": data_root.exists(),
        },
        "test_pth_count": test_pth_count,
        "official_scripts_ready": official_scripts_ready,
        "checkpoint_ready": checkpoint_ready,
        "official_3dmatch_layout_ready": official_layout_ready,
        "blockers": blockers,
        "status": "ASSETS_READY" if not blockers else "ASSETS_BLOCKED",
    }
    stage = output_root / "server_asset_audit"
    write_json(stage / "server_asset_audit.json", audit)
    write_md(stage / "server_asset_audit.md", audit)
    return audit


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    parser.add_argument("--geotransformer_root", default=layout["GEOTRANSFORMER_ROOT"])
    parser.add_argument("--threedmatch_root", default=layout["THREEDMATCH_ROOT"])
    args = parser.parse_args()
    audit = audit_assets(Path(args.output_root), Path(args.geotransformer_root), Path(args.threedmatch_root))
    print(json.dumps({"status": audit["status"], "blockers": audit["blockers"]}, indent=2))
    return 0 if audit["status"] == "ASSETS_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())

