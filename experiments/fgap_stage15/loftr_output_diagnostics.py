import importlib.util
import importlib.machinery
import os
import sys
import time
import types
from typing import Dict, Iterable, List, Tuple

import numpy as np

from experiments.fgap_stage15.scannet_baseline_metric_adapter import metadata_map


def purge_src_modules() -> None:
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


def install_loguru_shim() -> None:
    if importlib.util.find_spec("loguru") is not None or "loguru" in sys.modules:
        return

    class _NoopLogger:
        def __init__(self):
            self._core = types.SimpleNamespace(levels={"INFO": None, "DEBUG": None, "WARNING": None, "ERROR": None, "CRITICAL": None})

        def log(self, *args, **kwargs):
            return None

        def _log(self, *args, **kwargs):
            return None

        def __getattr__(self, name):
            return lambda *args, **kwargs: None

    mod = types.ModuleType("loguru")
    mod.logger = _NoopLogger()
    mod._Logger = _NoopLogger
    mod.__spec__ = importlib.machinery.ModuleSpec("loguru", loader=None)
    sys.modules["loguru"] = mod


def image_path(root: str, name: str) -> str:
    return os.path.join(root, name)


def load_gray_640(path: str):
    import cv2

    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"failed to read image: {path}")
    return cv2.resize(img, (640, 480))


def load_loftr_model(repo_path: str, checkpoint_path: str, config_variant: str, threshold: float, device: str):
    import torch

    purge_src_modules()
    install_loguru_shim()
    repo = os.path.abspath(repo_path)
    sys.path.insert(0, repo)
    try:
        from src.config.default import get_cfg_defaults
        from src.loftr import LoFTR, default_cfg
        from src.utils.misc import lower_config
    finally:
        if sys.path and sys.path[0] == repo:
            sys.path.pop(0)

    if config_variant == "default_cfg":
        cfg = default_cfg.copy()
        cfg["match_coarse"]["thr"] = threshold
    else:
        ycfg = get_cfg_defaults()
        if config_variant == "indoor_ds_eval_new":
            ycfg.merge_from_file(os.path.join(repo, "configs", "loftr", "indoor", "scannet", "loftr_ds_eval_new.py"))
        elif config_variant == "indoor_ds_eval":
            ycfg.merge_from_file(os.path.join(repo, "configs", "loftr", "indoor", "scannet", "loftr_ds_eval.py"))
        else:
            raise ValueError(f"unknown LoFTR config variant: {config_variant}")
        ycfg.LOFTR.MATCH_COARSE.THR = threshold
        cfg = lower_config(ycfg)["loftr"]

    model = LoFTR(config=cfg)
    state = torch.load(checkpoint_path, map_location="cpu")
    load_result = model.load_state_dict(state["state_dict"], strict=False)
    model.eval().to(device)
    return model, {
        "config_variant": config_variant,
        "threshold": threshold,
        "missing_keys": ";".join(load_result.missing_keys[:80]),
        "unexpected_keys": ";".join(load_result.unexpected_keys[:80]),
        "num_missing_keys": len(load_result.missing_keys),
        "num_unexpected_keys": len(load_result.unexpected_keys),
        "eval_mode": not model.training,
        "device": device,
    }


def infer_loftr_pair(model, img0: np.ndarray, img1: np.ndarray, device: str) -> Dict[str, object]:
    import torch

    with torch.no_grad():
        batch = {
            "image0": torch.from_numpy(img0)[None, None].float().to(device) / 255.0,
            "image1": torch.from_numpy(img1)[None, None].float().to(device) / 255.0,
        }
        model(batch)
        mkpts0 = batch.get("mkpts0_f")
        mkpts1 = batch.get("mkpts1_f")
        conf = batch.get("mconf")
        if mkpts0 is None or mkpts1 is None:
            return {"mkpts0": np.zeros((0, 2), dtype=np.float32), "mkpts1": np.zeros((0, 2), dtype=np.float32), "conf": np.zeros((0,), dtype=np.float32)}
        return {
            "mkpts0": mkpts0.detach().cpu().numpy(),
            "mkpts1": mkpts1.detach().cpu().numpy(),
            "conf": conf.detach().cpu().numpy() if conf is not None else np.ones((len(mkpts0),), dtype=np.float32),
        }


def metric_for_points(mkpts0: np.ndarray, mkpts1: np.ndarray, pair_id: str, pair_list: str, image_root: str, superglue_root: str) -> Dict[str, object]:
    from experiments.fgap_stage8.scannet_superglue_eval_adapter import evaluate_matches_official_style, official_scaled_pose

    meta = metadata_map(pair_list)[pair_id]
    K0, K1, T, *_ = official_scaled_pose(meta, image_root, superglue_root)
    metric = evaluate_matches_official_style(mkpts0, mkpts1, max(1, len(mkpts0)), K0, K1, T, superglue_root)
    return {
        "num_matches": metric["num_matches"],
        "num_inliers": metric["num_inliers"],
        "precision": 100.0 * float(metric["precision"]),
        "matching_score": 100.0 * float(metric["matching_score"]),
        "pose_error_R": metric["pose_error_R"],
        "pose_error_t": metric["pose_error_t"],
        "pose_error_max": metric["pose_error_max"],
        "metric_status": metric["metric_status"],
        "metric_notes": metric["metric_notes"],
    }


def summarize_metrics(rows: List[Dict[str, object]], superglue_root: str, method: str) -> Dict[str, object]:
    from experiments.fgap_stage8.scannet_superglue_eval_adapter import summarize_metrics as _summarize

    normalized = [{**r, "precision": float(r["precision"]) / 100.0, "matching_score": float(r["matching_score"]) / 100.0} for r in rows]
    out = _summarize(normalized, superglue_root)
    out["method"] = method
    return out


def preprocessing_audit(pair_ids: Iterable[str], pair_list: str, image_root: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    metas = metadata_map(pair_list)
    for pid in pair_ids:
        meta = metas[pid]
        for side, image in [("image0", meta.image0), ("image1", meta.image1)]:
            img = load_gray_640(image_path(image_root, image))
            rows.append(
                {
                    "pair_id": pid,
                    "side": side,
                    "image": image,
                    "loaded": True,
                    "shape": str(tuple(img.shape)),
                    "height_multiple_of_8": img.shape[0] % 8 == 0,
                    "width_multiple_of_8": img.shape[1] % 8 == 0,
                    "min_value": int(np.min(img)),
                    "max_value": int(np.max(img)),
                    "mean_value": float(np.mean(img)),
                }
            )
    return rows


def run_loftr_diagnostics(pair_ids: List[str], args) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    import torch

    repo = os.path.join(args.scannet_baseline_root, "LoFTR")
    superglue_root = os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoints_ok = os.path.exists(args.loftr_checkpoint)
    config_variants = ["default_cfg", "indoor_ds_eval", "indoor_ds_eval_new"]
    thresholds = [0.0, 0.05, 0.1, 0.2]
    metas = metadata_map(args.pair_list)
    load_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []
    orientation_rows: List[Dict[str, object]] = []
    match_rows: List[Dict[str, object]] = []
    corrected_rows: List[Dict[str, object]] = []
    best_setting = {"config_variant": "indoor_ds_eval_new", "threshold": 0.2, "orientation": "original", "mean_matches": -1.0}

    for variant in config_variants:
        for thr in thresholds:
            try:
                model, audit = load_loftr_model(repo, args.loftr_checkpoint, variant, thr, device)
                audit.update({"checkpoint_exists": checkpoints_ok, "checkpoint_path": args.loftr_checkpoint, "load_status": "PASS"})
            except Exception as exc:
                load_rows.append({"config_variant": variant, "threshold": thr, "checkpoint_exists": checkpoints_ok, "load_status": "FAIL", "error": repr(exc)})
                continue
            load_rows.append(audit)
            counts = []
            for pid in pair_ids:
                meta = metas[pid]
                img0 = load_gray_640(image_path(args.image_root, meta.image0))
                img1 = load_gray_640(image_path(args.image_root, meta.image1))
                for orientation, a, b in [("original", img0, img1), ("swapped", img1, img0)]:
                    t0 = time.time()
                    out = infer_loftr_pair(model, a, b, device)
                    mk0, mk1, conf = out["mkpts0"], out["mkpts1"], out["conf"]
                    if orientation == "swapped":
                        metric = metric_for_points(mk1, mk0, pid, args.pair_list, args.image_root, superglue_root)
                    else:
                        metric = metric_for_points(mk0, mk1, pid, args.pair_list, args.image_root, superglue_root)
                    row = {
                        "pair_id": pid,
                        "config_variant": variant,
                        "threshold": thr,
                        "orientation": orientation,
                        "num_matches_raw": int(len(mk0)),
                        "confidence_min": float(np.min(conf)) if len(conf) else 0.0,
                        "confidence_mean": float(np.mean(conf)) if len(conf) else 0.0,
                        "confidence_max": float(np.max(conf)) if len(conf) else 0.0,
                        "mkpts0_range": str((np.min(mk0, axis=0).tolist(), np.max(mk0, axis=0).tolist())) if len(mk0) else "",
                        "mkpts1_range": str((np.min(mk1, axis=0).tolist(), np.max(mk1, axis=0).tolist())) if len(mk1) else "",
                        "runtime_sec": time.time() - t0,
                        **metric,
                    }
                    threshold_rows.append(row)
                    orientation_rows.append(row.copy())
                    match_rows.append(row.copy())
                    counts.append(int(len(mk0)))
            mean_matches = float(np.mean(counts)) if counts else 0.0
            if mean_matches > best_setting["mean_matches"]:
                best_setting = {"config_variant": variant, "threshold": thr, "orientation": "original", "mean_matches": mean_matches}

    corrected_summary: Dict[str, object] = {"method": "LoFTR corrected", "status": "BLOCKED_BAD_OUTPUT", "AUC@5": "NA", "AUC@10": "NA", "AUC@20": "NA", "P": "NA", "MS": "NA"}
    if best_setting["mean_matches"] >= 8:
        model, _ = load_loftr_model(repo, args.loftr_checkpoint, str(best_setting["config_variant"]), float(best_setting["threshold"]), device)
        for pid in pair_ids:
            meta = metas[pid]
            img0 = load_gray_640(image_path(args.image_root, meta.image0))
            img1 = load_gray_640(image_path(args.image_root, meta.image1))
            out = infer_loftr_pair(model, img0, img1, device)
            metric = metric_for_points(out["mkpts0"], out["mkpts1"], pid, args.pair_list, args.image_root, superglue_root)
            corrected_rows.append({"pair_id": pid, "method": "LoFTR corrected", "config_variant": best_setting["config_variant"], "threshold": best_setting["threshold"], **metric})
        corrected_summary = summarize_metrics(corrected_rows, superglue_root, "LoFTR corrected")
    reason = "corrected_setting_found" if corrected_rows else "all_tested_configs_produced_too_few_matches"
    diag = {"checkpoint_load_status": "PASS" if load_rows and any(r.get("load_status") == "PASS" for r in load_rows) else "FAIL", "reason_for_few_matches": reason, "best_setting": best_setting, "device": device}
    return diag, load_rows, preprocessing_audit(pair_ids, args.pair_list, args.image_root), threshold_rows, orientation_rows, match_rows, corrected_summary if corrected_rows else corrected_summary
