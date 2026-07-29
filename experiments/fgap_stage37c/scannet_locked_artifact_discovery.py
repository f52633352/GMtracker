from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", *PROTECTED],
        cwd=str(repo_root),
        text=True,
        capture_output=True,
        timeout=30,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def _first_existing(repo_root: Path, candidates: List[str]) -> Tuple[str, bool, List[str]]:
    for rel in candidates:
        if (repo_root / rel).exists():
            return rel, True, candidates
    return candidates[0], False, candidates


def discover_scannet_artifacts(repo_root: Path, outputs_dir: Path, output_dir: Path) -> Dict[str, object]:
    stage_dir = output_dir / "stage37c_a_artifact_discovery"
    stage19_dir = outputs_dir / "fgap_stage19_metric_aligned_external_baselines"
    stage19_scannet = stage19_dir / "stage19b_scannet"

    selected: Dict[str, str] = {}
    specs = [
        ("stage19_dashboard", [str(stage19_dir.relative_to(repo_root) / "stage19_dashboard.json")]),
        ("stage19_report", [str(stage19_dir.relative_to(repo_root) / "stage19_report.md")]),
        ("stage19_scannet_dir", [str(stage19_scannet.relative_to(repo_root))]),
        ("stage19_comparison", [str(stage19_scannet.relative_to(repo_root) / "scannet_metric_aligned_comparison.csv")]),
        ("stage19_split", [str(stage19_scannet.relative_to(repo_root) / "scannet_valid_pair_split.csv")]),
        ("stage16_dir", ["outputs/fgap_stage16_fapmatcher_loftr"]),
        ("stage16_config", ["outputs/fgap_stage16_fapmatcher_loftr/stage16d_selected3_smoke/selected_fapmatcher_loftr_config.json"]),
        ("loftr_root", ["external/scannet_baselines/LoFTR"]),
        ("loftr_checkpoint", ["external/scannet_baselines/checkpoints/loftr/indoor_ds_new.ckpt"]),
        ("scannet_image_root", [
            "external/SuperGluePretrainedNetwork/assets/scannet_sample_images",
            "external/scannet_baselines/LoFTR/assets/scannet_sample_images",
        ]),
        ("scannet_pair_list", [
            "external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt",
            "external/scannet_baselines/LoFTR/assets/scannet_sample_pairs_with_gt.txt",
        ]),
        ("scannet_metric_convention", ["outputs/fgap_stage8ij_scannet_recovery/stage8i_c_convention_search/best_convention.json"]),
        ("scannet_valid_pairs_dir", ["outputs/fgap_stage8ij_scannet_recovery/stage8i_d_valid_pairs"]),
        ("teacher_labels", [
            "outputs/fgap_stage8ij_scannet_recovery/stage8j_valid_pair_strict_fapmatcher/combined_scannet_llm_parsed.jsonl",
            "outputs/fgap_stage8_strict_fidelity_scannet/stage8c_scannet_student/scannet_llm_parsed.jsonl",
        ]),
        ("descriptor_npz_dir", ["outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz"]),
    ]

    rows: List[Dict[str, object]] = []
    missing: List[Dict[str, object]] = []
    for name, candidates in specs:
        rel, exists, all_candidates = _first_existing(repo_root, candidates)
        selected[name] = rel
        row = {
            "artifact": name,
            "path": rel,
            "exists": exists,
            "required": True,
            "alternatives_checked": " | ".join(all_candidates),
        }
        rows.append(row)
        if not exists:
            missing.append({
                "artifact": name,
                "required": True,
                "missing_path": rel,
                "alternatives_checked": " | ".join(all_candidates),
                "blocker": "BLOCKED_SCANNET_ARTIFACT_MISSING",
            })

    dashboard = read_json(repo_root / selected["stage19_dashboard"], {})
    comparison_rows = read_csv(repo_root / selected["stage19_comparison"])
    split_rows = read_csv(repo_root / selected["stage19_split"])
    heldout_count = sum(1 for r in split_rows if r.get("split") == "heldout_eval")
    tune_count = sum(1 for r in split_rows if r.get("split") == "tune")

    write_csv(stage_dir / "scannet_artifact_discovery.csv", rows)
    write_csv(stage_dir / "scannet_missing_artifacts.csv", missing)
    write_text(
        stage_dir / "artifact_discovery_report.md",
        "# ScanNet Artifact Discovery\n\n"
        f"- required artifacts found: {len(rows) - len(missing)} / {len(rows)}\n"
        f"- missing artifacts: {len(missing)}\n"
        f"- held-out pairs recovered: {heldout_count}\n"
        f"- tune pairs recovered: {tune_count}\n"
        f"- Stage19 dashboard loaded: {bool(dashboard)}\n"
        f"- Stage19 comparison rows: {len(comparison_rows)}\n",
    )
    return {
        "rows": rows,
        "missing": missing,
        "selected": selected,
        "dashboard": dashboard,
        "comparison_rows": comparison_rows,
        "split_rows": split_rows,
        "artifact_discovery_passed": not missing,
    }

