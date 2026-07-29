import argparse
import csv
import json
import os
import subprocess
import sys
import time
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

SUMMARY_COLUMNS = [
    "method", "k", "feature_mode", "sensitivity_mode", "pairs", "mean_candidate_reduction",
    "mean_gt_retention", "mean_match_accuracy", "mean_precision_at_matched",
    "mean_assignment_agreement_with_full", "mean_runtime_ms", "nan_count", "inf_count",
]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def write_csv(path: str, columns: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def mean(values: Iterable[object]) -> float:
    clean = []
    for value in values:
        try:
            f = float(value)
        except Exception:
            continue
        if np.isfinite(f):
            clean.append(f)
    return float(np.mean(clean)) if clean else float("nan")


def fmt(value: object) -> str:
    try:
        f = float(value)
    except Exception:
        return "NA"
    return f"{f:.4f}" if np.isfinite(f) else "NA"


def read_pair_lines(pair_file: str, max_pairs: int) -> List[str]:
    rows = []
    with open(pair_file, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            rows.append(stripped)
            if len(rows) >= max_pairs:
                break
    return rows


def image_names_from_pair_line(line: str) -> Tuple[str, str]:
    parts = line.split()
    if len(parts) < 2:
        raise ValueError(f"Pair line has fewer than two columns: {line!r}")
    return parts[0], parts[1]


def find_superglue_scannet_assets(superglue_root: str) -> Dict[str, object]:
    assets = os.path.join(superglue_root, "assets")
    image_dir = os.path.join(assets, "scannet_sample_images")
    sample_pairs = os.path.join(assets, "scannet_sample_pairs_with_gt.txt")
    test_pairs = os.path.join(assets, "scannet_test_pairs_with_gt.txt")
    images = []
    if os.path.exists(image_dir):
        images = sorted(
            name for name in os.listdir(image_dir)
            if os.path.splitext(name.lower())[1] in {".jpg", ".jpeg", ".png"}
        )
    sample_rows = read_pair_lines(sample_pairs, max_pairs=100000) if os.path.exists(sample_pairs) else []
    test_rows = read_pair_lines(test_pairs, max_pairs=100000) if os.path.exists(test_pairs) else []
    valid_sample_rows = []
    for row in sample_rows:
        try:
            image0, image1 = image_names_from_pair_line(row)
        except ValueError:
            continue
        if os.path.exists(os.path.join(image_dir, image0)) and os.path.exists(os.path.join(image_dir, image1)):
            valid_sample_rows.append(row)
    return {
        "source": "superglue_scannet_sample_assets",
        "assets_dir": os.path.abspath(assets),
        "image_dir": os.path.abspath(image_dir),
        "sample_pairs_file": os.path.abspath(sample_pairs),
        "test_pairs_file": os.path.abspath(test_pairs),
        "image_dir_exists": os.path.exists(image_dir),
        "sample_pairs_exists": os.path.exists(sample_pairs),
        "test_pairs_exists": os.path.exists(test_pairs),
        "image_count": len(images),
        "sample_pair_rows": len(sample_rows),
        "valid_sample_pair_rows": len(valid_sample_rows),
        "test_pair_rows": len(test_rows),
        "geometry_columns_in_sample_pairs": bool(sample_rows and len(sample_rows[0].split()) > 2),
        "usable": bool(os.path.exists(image_dir) and len(valid_sample_rows) >= 1),
        "valid_rows": valid_sample_rows,
    }


def search_local_scannet_roots(search_roots: Sequence[str], max_roots: int = 20) -> List[Dict[str, object]]:
    found = []
    seen = set()
    for raw_root in search_roots:
        root = os.path.abspath(raw_root)
        if not os.path.exists(root) or root in seen:
            continue
        seen.add(root)
        for cur, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in {".git", "outputs", "external"} and not d.startswith(".")]
            base = os.path.basename(cur).lower()
            has_color = os.path.isdir(os.path.join(cur, "color"))
            has_pose = os.path.isdir(os.path.join(cur, "pose"))
            has_intrinsic = os.path.isdir(os.path.join(cur, "intrinsic"))
            looks_scene = base.startswith("scene") and ("_" in base)
            if looks_scene and has_color:
                color_dir = os.path.join(cur, "color")
                images = [
                    name for name in os.listdir(color_dir)
                    if os.path.splitext(name.lower())[1] in {".jpg", ".jpeg", ".png"}
                ]
                found.append(
                    {
                        "scene_dir": os.path.abspath(cur),
                        "color_count": len(images),
                        "has_pose": has_pose,
                        "has_intrinsic": has_intrinsic,
                    }
                )
                if len(found) >= max_roots:
                    return found
            if len(found) >= max_roots:
                return found
    return found


def audit_superglue_cli(superglue_root: str) -> Dict[str, object]:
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
    return {
        "match_pairs_py": os.path.abspath(match_pairs),
        "match_pairs_exists": os.path.exists(match_pairs),
        "weights": weights,
        "help_ok": help_ok,
        "help_error": help_error,
    }


def write_asset_audit(output_dir: str, command: str, cli: Dict[str, object], assets: Dict[str, object], local_roots: List[Dict[str, object]]) -> None:
    lines = [
        "# Stage 4C ScanNet Asset Audit",
        "",
        "This audit only checks for lightweight ScanNet-mini inputs. It does not download or validate the full ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        "## SuperGlue Repo",
        "",
        f"- `match_pairs.py` exists: {str(cli['match_pairs_exists']).lower()}",
        f"- CLI help works: {str(cli['help_ok']).lower()}",
        f"- Weights present: {cli['weights']}",
        "",
        "## SuperGlue ScanNet Sample Assets",
        "",
        f"- ScanNet sample image directory: `{assets['image_dir']}`",
        f"- Sample images: {assets['image_count']}",
        f"- Sample pair list: `{assets['sample_pairs_file']}`",
        f"- Sample pair rows: {assets['sample_pair_rows']}",
        f"- Valid sample rows with local images: {assets['valid_sample_pair_rows']}",
        f"- Pair list includes geometry columns: {str(assets['geometry_columns_in_sample_pairs']).lower()}",
        f"- Direct ScanNet-mini experiment can run: {str(assets['usable'] and cli['help_ok']).lower()}",
        "",
        "## Local ScanNet-Like Roots",
        "",
    ]
    if local_roots:
        for item in local_roots:
            lines.append(
                f"- `{item['scene_dir']}`: color={item['color_count']}, pose={str(item['has_pose']).lower()}, intrinsic={str(item['has_intrinsic']).lower()}"
            )
    else:
        lines.append("- None found in searched roots.")
    if cli.get("help_error"):
        lines.extend(["", "## SuperGlue Help Error", "", "```", str(cli["help_error"]), "```"])
    write_text(os.path.join(output_dir, "scannet_asset_audit.md"), "\n".join(lines))


def write_pairs(output_dir: str, selected_rows: Sequence[str]) -> str:
    pair_dir = os.path.join(output_dir, "pairs")
    ensure_dir(pair_dir)
    path = os.path.join(pair_dir, "scannet_mini_pairs.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in selected_rows:
            handle.write(row + "\n")
    pair_sources = []
    for row in selected_rows:
        image0, image1 = image_names_from_pair_line(row)
        pair_sources.append({"image0": image0, "image1": image1, "source": "SuperGlue ScanNet sample pair list"})
    write_csv(os.path.join(pair_dir, "scannet_mini_pair_sources.csv"), ["image0", "image1", "source"], pair_sources)
    return path


def run_superglue(superglue_root: str, pairs_path: str, image_root: str, output_dir: str, max_pairs: int, max_keypoints: int) -> Dict[str, object]:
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
        str(max_keypoints),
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
    start = time.perf_counter()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, text=True, capture_output=True, timeout=1800)
    return {
        "command": " ".join(cmd),
        "returncode": proc.returncode,
        "runtime_sec": time.perf_counter() - start,
        "stdout": proc.stdout[-6000:],
        "stderr": proc.stderr[-6000:],
    }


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
                "mean_candidate_reduction": mean(row["candidate_reduction"] for row in group),
                "mean_gt_retention": mean(row["gt_retention"] for row in group),
                "mean_match_accuracy": mean(row["match_accuracy"] for row in group),
                "mean_precision_at_matched": mean(row["precision_at_matched"] for row in group),
                "mean_assignment_agreement_with_full": mean(row["assignment_agreement_with_full"] for row in group),
                "mean_runtime_ms": mean(row["runtime_ms"] for row in group),
                "nan_count": int(sum(bool(row["has_nan"]) for row in group)),
                "inf_count": int(sum(bool(row["has_inf"]) for row in group)),
            }
        )
    return out


def write_report(path: str, command: str, assets: Dict[str, object], sg_result: Optional[Dict[str, object]], rows: Sequence[Dict[str, object]], summary_rows: Sequence[Dict[str, object]]) -> None:
    evaluated_pairs = len(set(row["pair_id"] for row in rows))
    feature_modes = sorted(set(str(row["feature_mode"]) for row in rows))
    gt_available = any(bool(row["gt_available"]) for row in rows)
    lines = [
        "# Stage 4C ScanNet-mini FGAP Image Matching",
        "",
        "This is a small controlled ScanNet-mini image-pair experiment, not a full ScanNet benchmark.",
        "",
        f"Command: `{command}`",
        "",
        "Original GMTracker source files modified: no.",
        "",
        "## Data",
        "",
        f"- Actual ScanNet source: SuperGlue ScanNet sample assets",
        f"- Image directory: `{assets['image_dir']}`",
        f"- Pair list: `{assets['sample_pairs_file']}`",
        f"- Valid ScanNet pairs selected: {min(int(assets['valid_sample_pair_rows']), evaluated_pairs if evaluated_pairs else int(assets['valid_sample_pair_rows']))}",
        f"- Pair list includes ground-truth geometry metadata: {str(assets['geometry_columns_in_sample_pairs']).lower()}",
        "",
        "## SuperGlue",
        "",
    ]
    if sg_result is None:
        lines.append("- SuperGlue was not run.")
    else:
        lines.extend(
            [
                f"- Return code: {sg_result.get('returncode')}",
                f"- Runtime seconds: {fmt(sg_result.get('runtime_sec'))}",
            ]
        )
        if int(sg_result.get("returncode", 1)) != 0:
            lines.extend(["", "### Error", "", "```", str(sg_result.get("stderr", "")), "```"])
    if not rows:
        lines.extend(
            [
                "",
                "## Result",
                "",
                "No FGAP image-matching rows were produced. See the audit and SuperGlue run logs for the blocker.",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Result",
                "",
                f"- Pairs evaluated: {evaluated_pairs}",
                f"- Descriptors used: {str('descriptor' in feature_modes).lower()}",
                f"- Feature modes: {', '.join(feature_modes)}",
                f"- SuperGlue matches available as evaluation labels: {str(gt_available).lower()}",
                "",
                "| method | k | feature | sensitivity | pairs | candidate reduction | match retention | match accuracy | agreement with full |",
                "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in summary_rows:
            lines.append(
                f"| {row['method']} | {row['k']} | {row['feature_mode']} | {row['sensitivity_mode']} | {row['pairs']} | "
                f"{fmt(row['mean_candidate_reduction'])} | {fmt(row['mean_gt_retention'])} | "
                f"{fmt(row['mean_match_accuracy'])} | {fmt(row['mean_assignment_agreement_with_full'])} |"
            )
        lines.extend(
            [
                "",
                "## Limitations",
                "",
                "- The evaluation labels are SuperGlue matches, not full ScanNet benchmark ground truth.",
                "- If `coordinate_feature_fallback` appears above, the SuperGlue output did not include descriptors, so the FGAP graph uses normalized keypoint-coordinate features.",
                "- This does not train SuperPoint, SuperGlue, GMatcher, or FGAP.",
                "- This result can only support a small supplementary ScanNet-mini sanity check.",
            ]
        )
    write_text(path, "\n".join(lines))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--superglue_root", default=os.path.join("external", "SuperGluePretrainedNetwork"))
    parser.add_argument("--search_roots", nargs="+", default=[r"D:\coding\C", ".", "data", "datasets"])
    parser.add_argument("--max_pairs", type=int, default=20)
    parser.add_argument("--max_keypoints", type=int, default=128)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--require_actual_scannet", action="store_true")
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage4c_scannet_mini"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dir(args.output_dir)
    command = "python " + " ".join(sys.argv)
    if args.max_pairs > 20:
        args.max_pairs = 20

    cli = audit_superglue_cli(args.superglue_root)
    assets = find_superglue_scannet_assets(args.superglue_root)
    local_roots = search_local_scannet_roots(args.search_roots)
    write_asset_audit(args.output_dir, command, cli, assets, local_roots)
    with open(os.path.join(args.output_dir, "scannet_mini_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe({"superglue_cli": cli, "assets": {k: v for k, v in assets.items() if k != "valid_rows"}, "local_scannet_roots": local_roots}), handle, indent=2)

    if not cli["match_pairs_exists"] or not cli["help_ok"]:
        write_report(os.path.join(args.output_dir, "stage4c_scannet_mini_report.md"), command, assets, None, [], [])
        print(json.dumps({"error": "superglue_cli_unavailable", "output_dir": args.output_dir}, indent=2))
        return 1
    if args.require_actual_scannet and not assets["usable"]:
        write_report(os.path.join(args.output_dir, "stage4c_scannet_mini_report.md"), command, assets, None, [], [])
        print(json.dumps({"error": "actual_scannet_assets_missing", "output_dir": args.output_dir}, indent=2))
        return 1
    if not assets["usable"]:
        write_report(os.path.join(args.output_dir, "stage4c_scannet_mini_report.md"), command, assets, None, [], [])
        print(json.dumps({"error": "no_usable_scannet_pairs", "output_dir": args.output_dir}, indent=2))
        return 1

    selected_rows = list(assets["valid_rows"][: args.max_pairs])
    pairs_path = write_pairs(args.output_dir, selected_rows)
    sg_dir = os.path.join(args.output_dir, "superglue_npz")
    sg_result = run_superglue(args.superglue_root, pairs_path, assets["image_dir"], sg_dir, len(selected_rows), args.max_keypoints)
    with open(os.path.join(args.output_dir, "superglue_run.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(sg_result), handle, indent=2)

    npz_files = sorted(os.path.join(sg_dir, name) for name in os.listdir(sg_dir) if name.endswith("_matches.npz")) if os.path.exists(sg_dir) else []
    rows: List[Dict[str, object]] = []
    if int(sg_result["returncode"]) == 0:
        for npz_path in npz_files[: args.max_pairs]:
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
    write_csv(os.path.join(args.output_dir, "scannet_mini_results.csv"), RESULT_COLUMNS, rows)
    write_csv(os.path.join(args.output_dir, "scannet_mini_method_summary.csv"), SUMMARY_COLUMNS, summary_rows)

    payload = {
        "command": command,
        "data_source": "SuperGlue ScanNet sample assets",
        "actual_scannet_used": True,
        "image_dir": assets["image_dir"],
        "pair_list": assets["sample_pairs_file"],
        "pairs_selected": len(selected_rows),
        "npz_files_generated": len(npz_files),
        "pairs_evaluated": len(set(row["pair_id"] for row in clean_rows)),
        "superglue_matches_available": any(bool(row["gt_available"]) for row in clean_rows),
        "feature_modes": sorted(set(str(row["feature_mode"]) for row in clean_rows)),
        "summary_rows": summary_rows,
        "caveat": "small controlled ScanNet-mini image-pair experiment; not full ScanNet benchmark",
    }
    with open(os.path.join(args.output_dir, "scannet_mini_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(json_safe(payload), handle, indent=2)
    write_report(os.path.join(args.output_dir, "stage4c_scannet_mini_report.md"), command, assets, sg_result, clean_rows, summary_rows)

    print(
        json.dumps(
            json_safe(
                {
                    "actual_scannet_used": True,
                    "pairs_selected": len(selected_rows),
                    "npz_files": len(npz_files),
                    "pairs_evaluated": payload["pairs_evaluated"],
                    "feature_modes": payload["feature_modes"],
                    "output_dir": args.output_dir,
                }
            ),
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
