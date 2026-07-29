from __future__ import annotations

import json
from pathlib import Path
from typing import Dict


LOCKED_3DMATCH_CONFIG = {
    "llm_prior_weight": 0.5,
    "anchor": "top75",
    "target": 0.6,
    "sensitivity_keep_weight": 2.0,
    "patch": 0.0,
    "overlap": 0.1,
}


def build_manifest(output_dir: Path, stage31_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source_stage31_manifest": str(stage31_dir / "reproducibility_manifest.json"),
        "tasks": {
            "MOT17": {
                "status_label": "MOT17_CONTROLLED_SUBSET",
                "rerun_policy": "if concrete final command and inputs are available",
                "official_benchmark": False,
            },
            "ScanNet": {
                "status_label": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
                "rerun_policy": "if concrete final command and inputs are available",
                "official_or_original_gmatcher": False,
            },
            "3DMatch": {
                "status_label": "THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE",
                "rerun_policy": "run Stage 29 locked equivalent",
                "locked_config": LOCKED_3DMATCH_CONFIG,
                "official_benchmark": False,
            },
        },
        "no_llm_api": True,
        "skip_cuda": True,
        "strict_no_tuning": True,
    }
    (output_dir / "final_locked_rerun_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = [
        "# Final Locked Rerun Manifest",
        "",
        "- MOT17 label: `MOT17_CONTROLLED_SUBSET`",
        "- ScanNet label: `SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE`",
        "- 3DMatch label: `THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE`",
        f"- 3DMatch locked config: `{json.dumps(LOCKED_3DMATCH_CONFIG)}`",
        "- No LLM API and no CUDA.",
    ]
    (output_dir / "final_locked_rerun_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest

