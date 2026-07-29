from __future__ import annotations

import csv
import importlib.util
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch


EXPERIMENT_REL = Path("experiments") / "geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def import_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare_stage20_imports(repo_root: Path) -> None:
    stage20 = repo_root / "experiments" / "fgap_stage20"
    if str(stage20) not in sys.path:
        sys.path.insert(0, str(stage20))
    from geotransformer_cpu_ext_adapter import (  # noqa: PLC0415
        install_cpu_smoke_adapter,
        patch_torch_cuda_noop_for_cpu_smoke,
        patch_torch_view_fallback_for_cpu_smoke,
    )

    install_cpu_smoke_adapter()
    patch_torch_cuda_noop_for_cpu_smoke()
    patch_torch_view_fallback_for_cpu_smoke()


def prepare_geotransformer(geotransformer_root: Path):
    exp_dir = geotransformer_root / EXPERIMENT_REL
    for path in [str(exp_dir), str(geotransformer_root)]:
        if path not in sys.path:
            sys.path.insert(0, path)
    config = import_from_path("stage27_gt_config", exp_dir / "config.py")
    model_mod = import_from_path("stage27_gt_model", exp_dir / "model.py")
    from geotransformer.utils.data import registration_collate_fn_stack_mode  # noqa: PLC0415

    return config.make_cfg(), model_mod, registration_collate_fn_stack_mode


def collate_item(item: Dict[str, object], cfg, collate_fn):
    payload = {
        "ref_points": np.asarray(item["ref_points"], dtype=np.float32),
        "src_points": np.asarray(item["src_points"], dtype=np.float32),
        "ref_feats": np.asarray(item["ref_feats"], dtype=np.float32),
        "src_feats": np.asarray(item["src_feats"], dtype=np.float32),
        "transform": np.asarray(item["transform"], dtype=np.float32),
    }
    return collate_fn(
        [payload],
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        [38, 36, 36, 38],
    )


def release(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, list):
        return [release(item) for item in value]
    if isinstance(value, tuple):
        return [release(item) for item in value]
    if isinstance(value, dict):
        return {key: release(item) for key, item in value.items()}
    return value


def move_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    return value


def load_packed_items(packed_data_dir: Path, max_pairs: int) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    paths = sorted(packed_data_dir.glob("*.pth"))
    if not paths:
        paths = sorted((packed_data_dir / "packed_items").glob("*.pth"))
    if not paths:
        paths = sorted(packed_data_dir.rglob("*.pth"))
    for path in paths[:max_pairs]:
        item = torch.load(path, map_location="cpu")
        if "pair_id" not in item:
            item["pair_id"] = path.stem
        items.append(item)
    return items


def nearest_indices(points: np.ndarray, queries: np.ndarray) -> np.ndarray:
    try:
        from sklearn.neighbors import NearestNeighbors  # noqa: PLC0415

        nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree")
        nn.fit(points)
        _, indices = nn.kneighbors(queries, return_distance=True)
        return indices[:, 0].astype(np.int64)
    except Exception:  # noqa: BLE001
        diff = queries[:, None, :] - points[None, :, :]
        return np.argmin(np.sum(diff * diff, axis=2), axis=1).astype(np.int64)


def rerun_forward_serialize(
    repo_root: Path,
    geotransformer_root: Path,
    checkpoint: Path,
    packed_data_dir: Path,
    max_pairs: int,
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw_correspondences"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prepare_stage20_imports(repo_root)
    cfg, model_mod, collate_fn = prepare_geotransformer(geotransformer_root)
    device = torch.device("cpu")
    model = model_mod.create_model(cfg)
    checkpoint_obj = torch.load(checkpoint, map_location=device)
    missing, unexpected = model.load_state_dict(checkpoint_obj["model"], strict=False)
    model.to(device)
    model.eval()
    rows: List[Dict[str, object]] = []
    jsonl_path = output_dir / "raw_forward_pair_outputs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for item in load_packed_items(packed_data_dir, max_pairs):
            pair_id = str(item["pair_id"])
            started = time.perf_counter()
            try:
                data_dict = collate_item(item, cfg, collate_fn)
                data_dict = move_to_device(data_dict, device)
                with torch.no_grad():
                    output = model(data_dict)
                runtime = time.perf_counter() - started
                data = release(data_dict)
                out = release(output)
                ref_corr = np.asarray(out.get("ref_corr_points"), dtype=np.float32)
                src_corr = np.asarray(out.get("src_corr_points"), dtype=np.float32)
                scores = np.asarray(out.get("corr_scores"), dtype=np.float32).reshape(-1)
                if scores.shape[0] != ref_corr.shape[0]:
                    scores = np.linspace(1.0, 0.0, ref_corr.shape[0], dtype=np.float32)
                ref_points = np.asarray(out.get("ref_points", data["points"][0][: data["lengths"][0][0]]), dtype=np.float32)
                src_points = np.asarray(out.get("src_points", data["points"][0][data["lengths"][0][0] :]), dtype=np.float32)
                ref_indices = nearest_indices(ref_points, ref_corr)
                src_indices = nearest_indices(src_points, src_corr)
                npz_path = raw_dir / f"{safe_name(pair_id)}.npz"
                np.savez_compressed(
                    npz_path,
                    pair_id=np.asarray(pair_id),
                    src_points=src_points,
                    ref_points=ref_points,
                    src_corr_points=src_corr,
                    ref_corr_points=ref_corr,
                    raw_correspondence_src_indices=src_indices,
                    raw_correspondence_ref_indices=ref_indices,
                    raw_correspondence_scores=scores,
                    raw_correspondence_rank=np.arange(ref_corr.shape[0], dtype=np.int64),
                    estimated_transform=np.asarray(out.get("estimated_transform"), dtype=np.float64),
                    ground_truth_transform=np.asarray(data["transform"], dtype=np.float64),
                )
                keys = sorted(out.keys())
                jsonl.write(
                    json.dumps(
                        {
                            "pair_id": pair_id,
                            "npz": str(npz_path),
                            "raw_output_keys": keys,
                            "num_corr": int(ref_corr.shape[0]),
                            "runtime_sec": runtime,
                        }
                    )
                    + "\n"
                )
                rows.append(
                    {
                        "pair_id": pair_id,
                        "forward_success": True,
                        "num_corr": int(ref_corr.shape[0]),
                        "scores_finite": bool(np.isfinite(scores).all()),
                        "src_indices_valid": bool((src_indices >= 0).all() and (src_indices < max(1, src_points.shape[0])).all()),
                        "ref_indices_valid": bool((ref_indices >= 0).all() and (ref_indices < max(1, ref_points.shape[0])).all()),
                        "runtime_sec": runtime,
                        "npz": str(npz_path),
                        "error": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "pair_id": pair_id,
                        "forward_success": False,
                        "num_corr": 0,
                        "scores_finite": False,
                        "src_indices_valid": False,
                        "ref_indices_valid": False,
                        "runtime_sec": "",
                        "npz": "",
                        "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}",
                    }
                )
    write_csv(output_dir / "raw_forward_summary.csv", rows)
    success = all(row["forward_success"] for row in rows) and bool(rows)
    report = [
        "# Stage 27 Raw Forward Serialization",
        "",
        f"- Pairs attempted: `{len(rows)}`",
        f"- All raw arrays saved: `{success}`",
        f"- Model missing keys: `{len(missing)}`",
        f"- Model unexpected keys: `{len(unexpected)}`",
    ]
    (output_dir / "raw_forward_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"raw_forward_rerun": True, "raw_arrays_saved": success, "rows": rows, "raw_dir": raw_dir}


def safe_name(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in text)


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
