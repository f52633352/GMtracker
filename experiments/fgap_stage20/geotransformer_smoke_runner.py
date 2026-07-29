from __future__ import annotations

import importlib.util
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


def prepare_imports(geotransformer_root: Path):
    exp_dir = geotransformer_root / EXPERIMENT_REL
    for path in [str(exp_dir), str(geotransformer_root)]:
        if path not in sys.path:
            sys.path.insert(0, path)
    config = import_from_path("stage20d_gt_config", exp_dir / "config.py")
    model_mod = import_from_path("stage20d_gt_model", exp_dir / "model.py")
    from geotransformer.utils.data import registration_collate_fn_stack_mode

    return config, model_mod, registration_collate_fn_stack_mode


def collate_item(item: Dict[str, object], cfg, registration_collate_fn_stack_mode):
    neighbor_limits = [38, 36, 36, 38]
    payload = {
        "ref_points": np.asarray(item["ref_points"], dtype=np.float32),
        "src_points": np.asarray(item["src_points"], dtype=np.float32),
        "ref_feats": np.asarray(item["ref_feats"], dtype=np.float32),
        "src_feats": np.asarray(item["src_feats"], dtype=np.float32),
        "transform": np.asarray(item["transform"], dtype=np.float32),
    }
    return registration_collate_fn_stack_mode(
        [payload],
        cfg.backbone.num_stages,
        cfg.backbone.init_voxel_size,
        cfg.backbone.init_radius,
        neighbor_limits,
    )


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


def load_model(geotransformer_root: Path, checkpoint_path: Path, device: torch.device):
    config, model_mod, collate_fn = prepare_imports(geotransformer_root)
    cfg = config.make_cfg()
    model = model_mod.create_model(cfg)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    model.to(device)
    model.eval()
    return cfg, model, collate_fn, checkpoint, list(missing), list(unexpected)


def collate_validate(geotransformer_root: Path, items: List[Dict[str, object]]) -> List[Dict[str, object]]:
    try:
        config, _, collate_fn = prepare_imports(geotransformer_root)
        cfg = config.make_cfg()
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
        return [
            {
                "pair_id": item.get("pair_id", ""),
                "collate_ready": False,
                "error": error,
            }
            for item in items
        ]
    rows = []
    for item in items:
        row = {"pair_id": item.get("pair_id", ""), "collate_ready": False, "error": ""}
        try:
            collated = collate_item(item, cfg, collate_fn)
            row.update(
                {
                    "collate_ready": True,
                    "feature_shape": shape(collated.get("features")),
                    "points_stage0_shape": shape(collated.get("points", [None])[0]),
                    "lengths_stage0": str(collated.get("lengths", [None])[0].tolist()),
                    "neighbors_stages": len(collated.get("neighbors", [])),
                }
            )
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
        rows.append(row)
    return rows


def run_forward_smoke(
    geotransformer_root: Path,
    checkpoint_path: Path,
    items: List[Dict[str, object]],
    max_pairs: int,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_info: Dict[str, object] = {"device": str(device), "model_loaded": False}
    rows: List[Dict[str, object]] = []
    outputs: List[Dict[str, object]] = []
    try:
        cfg, model, collate_fn, checkpoint, missing, unexpected = load_model(geotransformer_root, checkpoint_path, device)
        model_info.update(
            {
                "model_loaded": True,
                "checkpoint_keys": ";".join(checkpoint.keys()),
                "missing_keys": ";".join(missing),
                "unexpected_keys": ";".join(unexpected),
            }
        )
    except Exception as exc:  # noqa: BLE001
        model_info.update({"load_error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]})
        return rows, outputs, model_info

    for item in items[:max_pairs]:
        row = {
            "pair_id": item.get("pair_id", ""),
            "forward_success": False,
            "output_keys": "",
            "num_corr": 0,
            "runtime_sec": "",
            "error": "",
        }
        try:
            data_dict = collate_item(item, cfg, collate_fn)
            data_dict = move_to_device(data_dict, device)
            started = time.perf_counter()
            with torch.no_grad():
                output_dict = model(data_dict)
            runtime = time.perf_counter() - started
            released_data = release(data_dict)
            released_output = release(output_dict)
            pair_output = {
                "pair_id": item.get("pair_id", ""),
                "transform": released_data["transform"],
                "estimated_transform": released_output.get("estimated_transform"),
                "ref_corr_points": released_output.get("ref_corr_points"),
                "src_corr_points": released_output.get("src_corr_points"),
                "corr_scores": released_output.get("corr_scores"),
            }
            num_corr = 0
            if pair_output["ref_corr_points"] is not None:
                num_corr = int(np.asarray(pair_output["ref_corr_points"]).shape[0])
            row.update(
                {
                    "forward_success": True,
                    "output_keys": ";".join(sorted(released_output.keys())),
                    "num_corr": num_corr,
                    "runtime_sec": f"{runtime:.4f}",
                }
            )
            outputs.append(pair_output)
        except Exception as exc:  # noqa: BLE001
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["traceback_tail"] = traceback.format_exc()[-2000:]
        rows.append(row)
    return rows, outputs, model_info


def shape(value) -> str:
    if isinstance(value, torch.Tensor):
        return "x".join(str(x) for x in value.shape)
    return ""
