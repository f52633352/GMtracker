import argparse
import csv
import json
import os
import subprocess
import sys
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage4.superglue_npz_adapter import load_superglue_case, run_superglue_case_methods


RESULT_COLUMNS = [
    "pair_id", "source_file", "method", "k", "n_src", "n_tgt", "candidate_before", "candidate_after",
    "candidate_reduction", "gt_available", "gt_retention", "match_accuracy", "precision_at_matched",
    "gt_correct", "gt_total", "assignment_agreement_with_full", "runtime_ms", "sensitivity_mode",
    "feature_mode", "has_nan", "has_inf",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _mean(values: Iterable[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def audit_superglue(superglue_root: str, output_dir: str) -> Dict[str, object]:
    match_pairs = os.path.join(superglue_root, "match_pairs.py")
    weights_dir = os.path.join(superglue_root, "models", "weights")
    weights = {
        "superpoint": os.path.exists(os.path.join(weights_dir, "superpoint_v1.pth")),
        "indoor": os.path.exists(os.path.join(weights_dir, "superglue_indoor.pth")),
        "outdoor": os.path.exists(os.path.join(weights_dir, "superglue_outdoor.pth")),
    }
    help_ok = False
    help_error = ""
    if os.path.exists(match_pairs):
        try:
            proc = subprocess.run([sys.executable, match_pairs, "--help"], cwd=REPO_ROOT, text=True, capture_output=True, timeout=60)
            help_ok = proc.returncode == 0
            help_error = proc.stderr.strip() if proc.returncode != 0 else ""
        except Exception as exc:
            help_error = repr(exc)
    audit = {
        "superglue_root": os.path.abspath(superglue_root),
        "match_pairs_exists": os.path.exists(match_pairs),
        "weights": weights,
        "help_ok": help_ok,
        "help_error": help_error,
    }
    lines = [
        "# SuperGlue Setup Audit",
        "",
        f"- SuperGlue root: `{audit['superglue_root']}`",
        f"- `match_pairs.py` exists: {str(audit['match_pairs_exists']).lower()}",
        f"- SuperPoint weights present: {str(weights['superpoint']).lower()}",
        f"- SuperGlue indoor weights present: {str(weights['indoor']).lower()}",
        f"- SuperGlue outdoor weights present: {str(weights['outdoor']).lower()}",
        f"- CLI help works: {str(help_ok).lower()}",
    ]
    if help_error:
        lines.extend(["", "## Help Error", "", "```", help_error, "```"])
    write_text(os.path.join(output_dir, "superglue_setup_audit.md"), "\n".join(lines))
    return audit


def _image_files(root: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png"}
    out = []
    if not os.path.exists(root):
        return out
    for cur, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not d.startswith(".") and d not in {"outputs", ".git", "external"}]
        for name in files:
            if os.path.splitext(name.lower())[1] in exts:
                out.append(os.path.join(cur, name))
        if len(out) > 5000:
            break
    return sorted(out)


def choose_image_root(search_roots: Sequence[str]) -> Tuple[str, str, List[str]]:
    preferred_scannet = []
    fallback = []
    for root in search_roots:
        if not os.path.exists(root):
            continue
        images = _image_files(root)
        if not images:
            continue
        if "scannet" in root.lower() or any("scannet" in p.lower() or os.path.basename(os.path.dirname(p)).lower().startswith("scene") for p in images[:200]):
            preferred_scannet.append((root, images))
        else:
            fallback.append((root, images))
    if preferred_scannet:
        root, images = preferred_scannet[0]
        return os.path.abspath(root), "ScanNet_or_scannet_named_images", images
    if fallback:
        root, images = fallback[0]
        return os.path.abspath(root), "local_or_MOT_images_non_ScanNet", images
    return "", "none", []


def build_pairs(image_root: str, images: Sequence[str], max_pairs: int, output_dir: str) -> Tuple[str, List[Dict[str, object]]]:
    ensure_dir(output_dir)
    by_dir: Dict[str, List[str]] = defaultdict(list)
    for path in images:
        by_dir[os.path.dirname(path)].append(path)
    pair_rows = []
    for directory in sorted(by_dir):
        files = sorted(by_dir[directory])
        if len(files) < 6:
            continue
        step = 5
        for idx in range(0, len(files) - step, max(1, step)):
            p0, p1 = files[idx], files[idx + step]
            rel0 = os.path.relpath(p0, image_root).replace("\\", "/")
            rel1 = os.path.relpath(p1, image_root).replace("\\", "/")
            pair_rows.append({"image0": rel0, "image1": rel1, "directory": directory})
            if len(pair_rows) >= max_pairs:
                break
        if len(pair_rows) >= max_pairs:
            break
    pairs_path = os.path.join(output_dir, "pairs.txt")
    with open(pairs_path, "w", encoding="utf-8", newline="\n") as handle:
        for row in pair_rows:
            handle.write(f"{row['image0']} {row['image1']}\n")
    write_csv(os.path.join(output_dir, "pair_sources.csv"), ["image0", "image1", "directory"], pair_rows)
    return pairs_path, pair_rows


def run_superglue(superglue_root: str, pairs_path: str, image_root: str, output_dir: str, max_pairs: int) -> Dict[str, object]:
    match_pairs = os.path.join(superglue_root, "match_pairs.py")
    cmd = [
        sys.executable,
        match_pairs,
        "--input_pairs",
        pairs_path,
        "--input_dir",
        image_root,
        "--output_dir",
        output_dir,
        "--resize",
        "640",
        "480",
        "--superglue",
        "indoor",
        "--max_keypoints",
        "512",
        "--nms_radius",
        "4",
        "--keypoint_threshold",
        "0.005",
        "--match_threshold",
        "0.2",
        "--max_length",
        str(max_pairs),
        "--cache",
        "--force_cpu",
    ]
    proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, timeout=1800)
    return {"command": " ".join(cmd), "returncode": proc.returncode, "stdout": proc.stdout[-4000:], "stderr": proc.stderr[-4000:]}


def summarize(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], row["k"], row["feature_mode"], row["sensitivity_mode"])].append(row)
    out = []
    for (method, k, feature_mode, sensitivity_mode), group in sorted(groups.items()):
        out.append(
            {
                "method": method,
                "k": k,
                "feature_mode": feature_mode,
                "sensitivity_mode": sensitivity_mode,
                "pairs": len(group),
                "mean_candidate_reduction": _mean(row["candidate_reduction"] for row in group),
                "mean_gt_retention": _mean(row["gt_retention"] for row in group),
                "mean_match_accuracy": _mean(row["match_accuracy"] for row in group),
                "mean_precision_at_matched": _mean(row["precision_at_matched"] for row in group),
                "mean_assignment_agreement_with_full": _mean(row["assignment_agreement_with_full"] for row in group),
                "nan_count": int(sum(bool(row["has_nan"]) for row in group)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in group)),
            }
        )
    return out


def write_report(path: str, command: str, setup: Dict[str, object], image_source: str, pair_rows: Sequence[Dict[str, object]], npz_count: int, rows: Sequence[Dict[str, object]], summary_rows: Sequence[Dict[str, object]], sg_result: Optional[Dict[str, object]]) -> None:
    lines = [
        "# Stage 4B-mini SuperGlue Image-Pair FGAP",
        "",
        "This is a small controlled image-pair experiment, not a ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Setup",
        "",
        f"- SuperGlue cloned/present: {str(setup.get('match_pairs_exists')).lower()}",
        f"- Weights present: {setup.get('weights')}",
        f"- SuperGlue CLI usable: {str(setup.get('help_ok')).lower()}",
        f"- Image source: {image_source}",
        f"- Pairs generated: {len(pair_rows)}",
        f"- `.npz` files generated: {npz_count}",
        "",
    ]
    if sg_result and int(sg_result.get("returncode", 1)) != 0:
        lines.extend(["## SuperGlue Error", "", "```", str(sg_result.get("stderr", "")), "```", ""])
    if not rows:
        lines.extend(["## Result", "", "FGAP mini experiment did not run because SuperGlue did not produce usable `.npz` files."])
    else:
        gt = any(bool(row["gt_available"]) for row in rows)
        feature_modes = sorted(set(str(row["feature_mode"]) for row in rows))
        lines.extend(
            [
                "## Result",
                "",
                f"- Pairs evaluated: {len(set(row['pair_id'] for row in rows))}",
                f"- GT/SuperGlue matches available: {str(gt).lower()}",
                f"- Feature modes: {', '.join(feature_modes)}",
                "",
                "| method | k | feature | mode | pairs | cand red | GT retention | accuracy | agreement full |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in summary_rows:
            lines.append(
                f"| {row['method']} | {row['k']} | {row['feature_mode']} | {row['sensitivity_mode']} | {row['pairs']} | "
                f"{_fmt(row['mean_candidate_reduction'])} | {_fmt(row['mean_gt_retention'])} | "
                f"{_fmt(row['mean_match_accuracy'])} | {_fmt(row['mean_assignment_agreement_with_full'])} |"
            )
        lines.extend(
            [
                "",
                "## Caveat",
                "",
                "If `coordinate_feature_fallback` appears above, descriptors were not saved by SuperGlue and this is not descriptor-based matching. Treat it as a small graph-pruning smoke test only.",
            ]
        )
    write_text(path, "\n".join(lines))


def _fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--superglue_root", default=os.path.join("external", "SuperGluePretrainedNetwork"))
    parser.add_argument("--search_roots", nargs="+", default=[r"D:\coding\C\MOT17\train", ".", "data", "datasets"])
    parser.add_argument("--max_pairs", type=int, default=20)
    parser.add_argument("--max_keypoints", type=int, default=128)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage4b_mini"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)
    if args.max_pairs > 30:
        args.max_pairs = 30
    setup = audit_superglue(args.superglue_root, args.output_dir)
    if not setup["match_pairs_exists"] or not setup["help_ok"]:
        write_report(os.path.join(args.output_dir, "stage4b_mini_report.md"), command, setup, "none", [], 0, [], [], None)
        print(json.dumps({"error": "superglue_setup_failed", "output_dir": args.output_dir}, indent=2))
        return 1
    image_root, source_label, images = choose_image_root(args.search_roots)
    pair_dir = os.path.join(args.output_dir, "image_pairs")
    pairs_path, pair_rows = build_pairs(image_root, images, args.max_pairs, pair_dir)
    if len(pair_rows) == 0:
        write_report(os.path.join(args.output_dir, "stage4b_mini_report.md"), command, setup, source_label, pair_rows, 0, [], [], None)
        print(json.dumps({"error": "no_image_pairs", "output_dir": args.output_dir}, indent=2))
        return 1
    sg_dir = os.path.join(args.output_dir, "superglue_npz")
    sg_result = run_superglue(args.superglue_root, pairs_path, image_root, sg_dir, len(pair_rows))
    with open(os.path.join(args.output_dir, "superglue_run.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(sg_result), handle, indent=2)
    npz_files = sorted(os.path.join(sg_dir, name) for name in os.listdir(sg_dir) if name.endswith("_matches.npz")) if os.path.exists(sg_dir) else []
    rows: List[Dict[str, object]] = []
    if int(sg_result["returncode"]) == 0:
        for idx, npz_path in enumerate(npz_files[: args.max_pairs]):
            try:
                case = load_superglue_case(npz_path, max_keypoints=args.max_keypoints)
                rows.extend(run_superglue_case_methods(case, args.methods, args.k_values, probe_budget_nodes=args.probe_budget_nodes))
            except Exception as exc:
                rows.append(
                    {
                        "pair_id": os.path.splitext(os.path.basename(npz_path))[0],
                        "source_file": npz_path,
                        "method": "load_failed",
                        "k": 0,
                        "n_src": 0,
                        "n_tgt": 0,
                        "candidate_before": 0,
                        "candidate_after": 0,
                        "candidate_reduction": float("nan"),
                        "gt_available": False,
                        "gt_retention": float("nan"),
                        "match_accuracy": float("nan"),
                        "precision_at_matched": float("nan"),
                        "gt_correct": float("nan"),
                        "gt_total": float("nan"),
                        "assignment_agreement_with_full": float("nan"),
                        "runtime_ms": 0.0,
                        "sensitivity_mode": repr(exc)[:120],
                        "feature_mode": "load_failed",
                        "has_nan": False,
                        "has_inf": False,
                    }
                )
    clean_rows = [row for row in rows if row["method"] != "load_failed"]
    summary_rows = summarize(clean_rows)
    write_csv(os.path.join(args.output_dir, "scannet_or_imagepair_mini_results.csv"), RESULT_COLUMNS, rows)
    write_csv(
        os.path.join(args.output_dir, "scannet_or_imagepair_mini_method_summary.csv"),
        ["method", "k", "feature_mode", "sensitivity_mode", "pairs", "mean_candidate_reduction", "mean_gt_retention", "mean_match_accuracy", "mean_precision_at_matched", "mean_assignment_agreement_with_full", "nan_count", "inf_count"],
        summary_rows,
    )
    payload = {
        "command": command,
        "image_source": source_label,
        "image_root": image_root,
        "pairs_generated": len(pair_rows),
        "npz_files_generated": len(npz_files),
        "pairs_evaluated": len(set(row["pair_id"] for row in clean_rows)),
        "gt_or_superglue_matches_available": any(bool(row["gt_available"]) for row in clean_rows),
        "feature_modes": sorted(set(str(row["feature_mode"]) for row in clean_rows)),
        "summary_rows": summary_rows,
        "caveat": "small controlled image-pair experiment; not ScanNet benchmark",
    }
    with open(os.path.join(args.output_dir, "scannet_or_imagepair_mini_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(_json_safe(payload), handle, indent=2)
    write_report(os.path.join(args.output_dir, "stage4b_mini_report.md"), command, setup, source_label, pair_rows, len(npz_files), clean_rows, summary_rows, sg_result)
    print(json.dumps(_json_safe({"pairs_generated": len(pair_rows), "npz_files": len(npz_files), "pairs_evaluated": payload["pairs_evaluated"], "output_dir": args.output_dir}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
