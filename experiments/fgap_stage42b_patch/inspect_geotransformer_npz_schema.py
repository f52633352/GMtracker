from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence


FEATURE_RELATIVE = Path(
    "output/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/features/3DMatch"
)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def find_npz_files(geotransformer_root: Path) -> List[Path]:
    feature_root = geotransformer_root / FEATURE_RELATIVE
    if not feature_root.exists():
        return []
    return sorted(feature_root.rglob("*.npz"))


def scene_name(path: Path) -> str:
    parts = path.parts
    if "3DMatch" in parts:
        idx = parts.index("3DMatch")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return path.parent.name


def sample_across_scenes(files: Sequence[Path], limit: int = 20) -> List[Path]:
    by_scene: Dict[str, List[Path]] = defaultdict(list)
    for path in files:
        by_scene[scene_name(path)].append(path)
    for paths in by_scene.values():
        paths.sort()
    sampled: List[Path] = []
    scene_order = sorted(by_scene)
    while len(sampled) < limit and any(by_scene.values()):
        for scene in scene_order:
            if by_scene[scene]:
                sampled.append(by_scene[scene].pop(0))
                if len(sampled) >= limit:
                    break
    return sampled


def _numeric_min_max(array) -> Dict[str, object]:
    if array.size == 0:
        return {"min": None, "max": None}
    if array.size > 1_000_000:
        return {"min": "SKIPPED_LARGE_ARRAY", "max": "SKIPPED_LARGE_ARRAY"}
    try:
        finite = array.reshape(-1)
        return {"min": float(finite.min()), "max": float(finite.max())}
    except Exception as exc:
        return {"min": f"ERROR:{exc!r}", "max": f"ERROR:{exc!r}"}


def inspect_npz(path: Path) -> Dict[str, object]:
    import numpy as np

    arrays: Dict[str, object] = {}
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        for key in keys:
            arr = data[key]
            item: Dict[str, object] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
            }
            if arr.dtype.kind in {"b", "i", "u", "f"}:
                item.update(_numeric_min_max(arr))
            arrays[key] = item
    return {
        "file_path": str(path),
        "file_size": path.stat().st_size,
        "scene": scene_name(path),
        "top_level_keys": keys,
        "arrays": arrays,
    }


def classify_candidate_keys(keys: Iterable[str]) -> Dict[str, List[str]]:
    key_list = list(keys)
    lower = {key: key.lower() for key in key_list}

    def pick(*needles: str) -> List[str]:
        return [key for key, low in lower.items() if all(needle in low for needle in needles)]

    candidates = {
        "ref_points": pick("ref", "point") + pick("ref", "points"),
        "src_points": pick("src", "point") + pick("src", "points"),
        "ref_corr_indices": pick("ref", "corr", "indice") + pick("ref", "corr", "index"),
        "src_corr_indices": pick("src", "corr", "indice") + pick("src", "corr", "index"),
        "corr_scores": pick("corr", "score") + pick("matching", "score"),
        "estimated_transform": pick("estimated", "transform") + pick("est", "transform"),
        "ground_truth_transform": pick("ground", "truth", "transform") + pick("gt", "transform"),
        "overlap_or_pir_labels": pick("overlap") + pick("pir") + pick("label"),
        "scene_or_pair_id": pick("scene") + pick("pair") + pick("id"),
    }
    return {name: sorted(set(values)) for name, values in candidates.items()}


def summarize_candidates(samples: Sequence[Mapping[str, object]]) -> Dict[str, List[str]]:
    all_keys: List[str] = []
    for sample in samples:
        all_keys.extend(str(key) for key in sample.get("top_level_keys", []))
    return classify_candidate_keys(sorted(set(all_keys)))


def flatten_inventory(samples: Sequence[Mapping[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for sample in samples:
        arrays = sample.get("arrays", {})
        if not isinstance(arrays, Mapping):
            continue
        for key, info in arrays.items():
            if not isinstance(info, Mapping):
                continue
            rows.append(
                {
                    "file_path": sample.get("file_path"),
                    "file_size": sample.get("file_size"),
                    "scene": sample.get("scene"),
                    "key": key,
                    "shape": json.dumps(info.get("shape")),
                    "dtype": info.get("dtype"),
                    "min": info.get("min"),
                    "max": info.get("max"),
                }
            )
    return rows


def inspect_schema(geotransformer_root: Path, output_dir: Path, sample_limit: int = 20) -> Dict[str, object]:
    files = find_npz_files(geotransformer_root)
    selected = sample_across_scenes(files, limit=sample_limit)
    samples: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []
    for path in selected:
        try:
            samples.append(inspect_npz(path))
        except Exception as exc:
            errors.append({"file_path": str(path), "error": repr(exc)})

    candidates = summarize_candidates(samples)
    required_groups_present = all(
        candidates.get(name)
        for name in ["ref_points", "src_points", "ref_corr_indices", "src_corr_indices", "corr_scores"]
    )
    verified = False
    result = {
        "status": "NPZ_SCHEMA_INSPECTED" if samples else "NPZ_SCHEMA_NOT_AVAILABLE",
        "geotransformer_root": str(geotransformer_root),
        "search_root": str(geotransformer_root / FEATURE_RELATIVE),
        "npz_files_found": len(files),
        "npz_files_sampled": len(samples),
        "samples": samples,
        "errors": errors,
        "candidate_correspondence_keys": candidates,
        "required_candidate_groups_present": bool(required_groups_present),
        "key_mapping_verified": bool(verified),
        "key_mapping_note": "Heuristic candidates are inventory only; key mapping remains unverified until confirmed against the official GeoTransformer schema.",
    }

    write_json(output_dir / "npz_schema_inventory.json", result)
    write_csv(output_dir / "npz_schema_inventory.csv", flatten_inventory(samples))
    lines = [
        "# GeoTransformer NPZ Schema Report",
        "",
        f"- status: `{result['status']}`",
        f"- search root: `{result['search_root']}`",
        f"- npz files found: `{result['npz_files_found']}`",
        f"- sampled files: `{result['npz_files_sampled']}`",
        f"- key mapping verified: `{result['key_mapping_verified']}`",
        "",
        "## Candidate Keys",
        "",
    ]
    for name, values in candidates.items():
        lines.append(f"- {name}: `{values}`")
    if errors:
        lines.extend(["", "## Inspection Errors", ""])
        for error in errors:
            lines.append(f"- `{error['file_path']}`: `{error['error']}`")
    ensure_dir(output_dir)
    (output_dir / "npz_schema_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
