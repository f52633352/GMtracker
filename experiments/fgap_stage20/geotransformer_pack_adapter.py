from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np


def audit_stage6_format(manifest: str, data_root: str, output_dir: Path, max_pairs: int) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    with open(manifest, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
            if len(pairs) >= max_pairs:
                break
    rows: List[Dict[str, object]] = []
    root = Path(data_root)
    for row in pairs:
        rel_src = str(row.get("source_fragment", "")).replace("data/3DMatch/", "")
        rel_tgt = str(row.get("target_fragment", "")).replace("data/3DMatch/", "")
        src = root / rel_src
        tgt = root / rel_tgt
        rows.append({
            "pair_id": row.get("pair_id", ""),
            "scene_id": row.get("scene_id", ""),
            "source_fragment": str(src).replace("\\", "/"),
            "source_exists": src.exists(),
            "target_fragment": str(tgt).replace("\\", "/"),
            "target_exists": tgt.exists(),
            "source_descriptor_manifest": row.get("source_descriptor", ""),
            "target_descriptor_manifest": row.get("target_descriptor", ""),
            "has_gt_transform": bool(row.get("gt_transform")),
            "num_eval_correspondences": row.get("num_eval_correspondences", ""),
            "format_gap": "GeoTransformer expects packed .pth tensors/dataset item, while Stage6 manifest stores file references and precomputed correspondence metadata.",
        })
    return {"pairs": pairs, "rows": rows}


def build_minimal_pack(audit: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    blocked = False
    for row in audit["rows"]:
        pair_id = row["pair_id"]
        out_path = output_dir / f"{pair_id}.npz"
        # This is an adapter placeholder containing metadata only. It is not the
        # official GeoTransformer pack format because reading PLY without open3d
        # is intentionally avoided until dependency readiness is fixed.
        np.savez_compressed(
            out_path,
            pair_id=pair_id,
            source_fragment=row["source_fragment"],
            target_fragment=row["target_fragment"],
        )
        manifest_rows.append({
            "pair_id": pair_id,
            "packed_path": str(out_path).replace("\\", "/"),
            "packed_format": "metadata_npz_placeholder",
            "official_geotransformer_ready": False,
            "blocker": "OPEN3D_REQUIRED_TO_READ_PLY_AND_BUILD_OFFICIAL_PACK",
        })
        blocked = True
    return {"manifest_rows": manifest_rows, "packed_pair_count": len(manifest_rows), "data_format_ready": not blocked}

