import importlib.util
import os
from typing import Dict, List, Tuple

from experiments.fgap_stage15.loftr_output_diagnostics import (
    infer_loftr_pair,
    install_loguru_shim,
    load_gray_640,
    metric_for_points,
    purge_src_modules,
    summarize_metrics,
)
from experiments.fgap_stage15.scannet_baseline_metric_adapter import metadata_map


def install_timm(output_dir: str, do_install: bool) -> Dict[str, object]:
    import subprocess
    import sys

    stage = os.path.join(output_dir, "stage15d_a_import_check")
    os.makedirs(stage, exist_ok=True)
    if importlib.util.find_spec("timm") is not None:
        with open(os.path.join(stage, "install_timm_log.txt"), "w", encoding="utf-8") as f:
            f.write("timm already importable; install skipped.\n")
        return {"install_attempted": False, "install_success": True, "command": ""}
    if not do_install:
        with open(os.path.join(stage, "install_timm_log.txt"), "w", encoding="utf-8") as f:
            f.write("timm missing; install flag not enabled.\n")
        return {"install_attempted": False, "install_success": False, "command": ""}
    cmd = [sys.executable, "-m", "pip", "install", "timm"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600)
    with open(os.path.join(stage, "install_timm_log.txt"), "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    return {"install_attempted": True, "install_success": proc.returncode == 0, "returncode": proc.returncode, "command": " ".join(cmd)}


def run_import_check(output_dir: str) -> Tuple[bool, List[Dict[str, object]]]:
    import csv

    names = ["timm", "torch", "einops", "yacs", "kornia", "pytorch_lightning", "cv2", "numpy"]
    rows: List[Dict[str, object]] = []
    for name in names:
        try:
            mod = __import__(name)
            rows.append({"import_name": name, "import_ok": True, "version": getattr(mod, "__version__", ""), "error": ""})
        except Exception as exc:
            rows.append({"import_name": name, "import_ok": False, "version": "", "error": repr(exc)})
    stage = os.path.join(output_dir, "stage15d_a_import_check")
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(stage, "import_check.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["import_name", "import_ok", "version", "error"])
        w.writeheader()
        w.writerows(rows)
    ok = all(bool(r["import_ok"]) for r in rows)
    lines = ["# Stage 15D Import Check", "", f"- import_check_pass: `{ok}`", ""]
    for row in rows:
        lines.append(f"- {row['import_name']}: `{row['import_ok']}` {row.get('version') or row.get('error')}")
    with open(os.path.join(stage, "import_check_report.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    return ok, rows


def run_quadtree_smoke(pair_ids: List[str], args) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    import sys
    import time
    import torch

    repo = os.path.abspath(os.path.join(args.scannet_baseline_root, "QuadTreeAttention", "FeatureMatching"))
    repo_parent = os.path.abspath(os.path.join(args.scannet_baseline_root, "QuadTreeAttention"))
    attention_pkg_root = os.path.join(repo_parent, "QuadTreeAttention")
    purge_src_modules()
    install_loguru_shim()
    sys.path.insert(0, attention_pkg_root)
    sys.path.insert(0, repo_parent)
    sys.path.insert(0, repo)
    try:
        from src.config.default import get_cfg_defaults
        from src.loftr import LoFTR
        from src.utils.misc import lower_config
    finally:
        if sys.path and sys.path[0] == repo:
            sys.path.pop(0)
        if sys.path and sys.path[0] == repo_parent:
            sys.path.pop(0)
        if sys.path and sys.path[0] == attention_pkg_root:
            sys.path.pop(0)

    config = get_cfg_defaults()
    config.merge_from_file(os.path.join(repo, "configs", "loftr", "indoor", "scannet", "loftr_ds_quadtree_eval.py"))
    config = lower_config(config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LoFTR(config=config["loftr"])
    state = torch.load(args.quadtree_checkpoint, map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=True)
    model.eval().to(device)
    metas = metadata_map(args.pair_list)
    superglue_root = os.path.join(args.scannet_baseline_root, "SuperGluePretrainedNetwork")
    rows: List[Dict[str, object]] = []
    for pid in pair_ids:
        meta = metas[pid]
        img0 = load_gray_640(os.path.join(args.image_root, meta.image0))
        img1 = load_gray_640(os.path.join(args.image_root, meta.image1))
        t0 = time.time()
        out = infer_loftr_pair(model, img0, img1, device)
        metric = metric_for_points(out["mkpts0"], out["mkpts1"], pid, args.pair_list, args.image_root, superglue_root)
        conf = out["conf"]
        rows.append(
            {
                "pair_id": pid,
                "method": "QuadTree/LoFTR indoor baseline",
                **metric,
                "runtime_sec": time.time() - t0,
                "device": device,
                "num_matches_raw": int(len(out["mkpts0"])),
                "confidence_mean": float(conf.mean()) if len(conf) else 0.0,
            }
        )
    return rows, summarize_metrics(rows, superglue_root, "QuadTree/LoFTR indoor baseline")
