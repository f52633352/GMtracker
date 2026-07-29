import os
from pathlib import Path
from typing import Dict, Iterable, List


KEYWORDS = [
    "train.py",
    "eval.py",
    "test.py",
    "match_pairs.py",
    "scannet",
    "ScanNet",
    "3dmatch",
    "3DMatch",
    "SuperGlue",
    "GeoTransformer",
    "GMatcher",
    "GMTracker",
    "checkpoint",
    "ckpt",
    "params",
    "weights",
    "model",
    "fold0",
    "fold1",
    "fold2",
    "metrics",
    "pose_auc",
    "MOTA",
    "IDF1",
    "FMR",
    "RR",
    "PIR",
    "config",
    "yaml",
    "json",
]


def _safe_exists(path: str) -> bool:
    try:
        return bool(path) and Path(path).exists()
    except OSError:
        return False


def scan_assets(roots: Iterable[str], max_hits: int = 5000) -> List[Dict[str, object]]:
    hits: List[Dict[str, object]] = []
    seen = set()
    for root in roots:
        if not root or not _safe_exists(root):
            continue
        root_path = Path(root)
        for dirpath, dirnames, filenames in os.walk(root_path):
            # Avoid very large or irrelevant caches.
            dirnames[:] = [d for d in dirnames if d not in {".git", "__pycache__", ".pytest_cache", "node_modules"}]
            for name in filenames:
                rel = str(Path(dirpath, name))
                low = rel.lower()
                matched = [kw for kw in KEYWORDS if kw.lower() in low or kw.lower() == name.lower()]
                if not matched:
                    continue
                if rel in seen:
                    continue
                seen.add(rel)
                hits.append(
                    {
                        "path": rel,
                        "name": name,
                        "matched_keywords": matched,
                        "suffix": Path(name).suffix,
                        "size_bytes": Path(rel).stat().st_size if Path(rel).exists() else 0,
                    }
                )
                if len(hits) >= max_hits:
                    return hits
    return hits


def build_inventory(args) -> Dict[str, object]:
    repo = Path(args.repo_root).resolve()
    roots = [str(repo), args.superglue_root] + list(args.scannet_roots or []) + list(args.threedmatch_roots or [])
    hits = scan_assets(roots)
    paths = [h["path"].replace("\\", "/") for h in hits]

    def any_path(*needles: str) -> bool:
        return any(all(n.lower() in p.lower() for n in needles) for p in paths)

    mot_ckpts = [p for p in paths if ("experiments/static/params" in p or "experiments/moving/params" in p) and p.endswith(".pt")]
    mot_full_data = _safe_exists(args.mot_root) and any(Path(args.mot_root).glob("MOT17-*"))
    scannet_sample_pairs = _safe_exists(str(repo / "external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt"))
    scannet_sample_images = _safe_exists(str(repo / "external/SuperGluePretrainedNetwork/assets/scannet_sample_images"))
    threedmatch_outputs = any_path("fgap_stage6") or any_path("3dmatch")

    inventory = {
        "asset_hit_count": len(hits),
        "asset_hits_sample": hits[:300],
        "MOT17": {
            "original_paper_baseline_methods": ["GMTracker", "GMT_CT", "published MOT17 Table I methods"],
            "original_code_exists_locally": any_path("GMMOT", "gmatching.py") and any_path("utils", "tracker.py"),
            "original_checkpoint_exists_locally": bool(mot_ckpts),
            "checkpoint_paths": mot_ckpts[:20],
            "original_training_script_exists_locally": any_path("trainGMMOT.py") or any_path("train.py"),
            "original_evaluation_script_exists_locally": any_path("motchallenge_tracking.py") or any_path("show_results.py"),
            "required_dataset_exists_locally": bool(mot_full_data),
            "dataset_root": args.mot_root,
            "official_metric_code_exists_locally": any_path("mot_style_metrics") or any_path("trackeval"),
            "previous_runs_used_original_code_path": True,
            "previous_runs_used_adapter_proxy_code": True,
            "previous_results_can_be_called_reproduction": False,
            "reason": "Local GMTracker code/checkpoints exist, but previous FGAP outputs are controlled subset/adapter experiments, not full official MOT17 reproduction unless full data and TrackEval protocol are verified.",
        },
        "ScanNet": {
            "original_paper_baseline_methods": ["NN+mutual", "NN+GMS", "NN+PointCN", "NN+OANet", "SuperGlue", "GMatcher", "LoFTR", "LoFTR+QuadTree", "QuadTree+Ours"],
            "original_code_exists_locally": any_path("SuperGluePretrainedNetwork") and any_path("match_pairs.py"),
            "original_checkpoint_exists_locally": any_path("superglue") or any_path("superpoint"),
            "original_training_script_exists_locally": False,
            "original_evaluation_script_exists_locally": any_path("match_pairs.py") or any_path("scannet_pose_metrics"),
            "required_dataset_exists_locally": bool(scannet_sample_pairs and scannet_sample_images),
            "full_dataset_exists_locally": False,
            "dataset_root": "external/SuperGluePretrainedNetwork/assets/scannet_sample_images",
            "official_metric_code_exists_locally": any_path("models/utils.py") or any_path("scannet_superglue_eval_adapter"),
            "previous_runs_used_original_code_path": False,
            "previous_runs_used_adapter_proxy_code": True,
            "previous_results_can_be_called_reproduction": False,
            "reason": "Only sample ScanNet pairs/SuperGlue utilities are present; Stage 8 uses frozen MOT GraphNet through a ScanNet adapter, not reproduced original ScanNet GMatcher/QuadTree pipeline.",
        },
        "3DMatch": {
            "original_paper_baseline_methods": ["GeoTransformer", "GeoTransformer+Graph Matching"],
            "original_code_exists_locally": any_path("GeoTransformer") or any_path("fgap_stage6"),
            "original_checkpoint_exists_locally": any_path("geotransformer", "pth") or any_path("3dmatch", "pth"),
            "original_training_script_exists_locally": any_path("3dmatch", "train"),
            "original_evaluation_script_exists_locally": any_path("threedmatch_paper_metrics") or any_path("3dmatch", "eval"),
            "required_dataset_exists_locally": threedmatch_outputs,
            "full_dataset_exists_locally": False,
            "official_metric_code_exists_locally": any_path("threedmatch_paper_metrics"),
            "previous_runs_used_original_code_path": False,
            "previous_runs_used_adapter_proxy_code": True,
            "previous_results_can_be_called_reproduction": False,
            "reason": "Current 3DMatch results are mini/proxy outputs; exact official PIR labels/full benchmark assets are not verified locally.",
        },
    }
    return inventory


def inventory_markdown(inv: Dict[str, object]) -> str:
    lines = ["# Original Experiment Inventory", ""]
    for dataset in ["MOT17", "ScanNet", "3DMatch"]:
        item = inv[dataset]
        lines.extend([f"## {dataset}", ""])
        for key, value in item.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    lines.append("## Asset Hit Sample")
    for hit in inv["asset_hits_sample"][:100]:
        lines.append(f"- {hit['path']} :: {hit['matched_keywords']}")
    return "\n".join(lines) + "\n"
