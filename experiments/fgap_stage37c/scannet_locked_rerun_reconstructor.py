from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37c.scannet_locked_artifact_discovery import read_json, write_json, write_text


EXPECTED_CONFIG = {
    "graph_type": "LoFTR-expanded",
    "expansion_k": 4,
    "candidate_reduction_target": 0.25,
    "anchor_policy": "top90",
    "min_candidates_per_source": 1,
    "sensitivity_keep_weight": 1.0,
    "patch_protect_weight": 0.25,
    "overlap_penalty": 0.1,
}


def _stage19_selected_config(repo_root: Path, selected: Dict[str, str]) -> Dict[str, object]:
    report_path = repo_root / selected["stage19_scannet_dir"] / "scannet_metric_aligned_report.md"
    data = read_json(report_path, {})
    cfg = dict(data.get("selected_config", {}))
    cfg.pop("config_id", None)
    return cfg


def reconstruct_locked_config(repo_root: Path, output_dir: Path, discovery: Dict[str, object]) -> Dict[str, object]:
    stage_dir = output_dir / "stage37c_b_command_reconstruction"
    selected = dict(discovery["selected"])
    blockers: List[str] = []
    if discovery["missing"]:
        blockers.append("BLOCKED_SCANNET_ARTIFACT_MISSING")

    cfg = _stage19_selected_config(repo_root, selected)
    if not cfg:
        cfg = read_json(repo_root / selected["stage16_config"], {})
        cfg.pop("config_id", None)
    if not cfg:
        blockers.append("BLOCKED_SCANNET_LOCKED_CONFIG_NOT_RECOVERED")

    mismatches = []
    for key, expected in EXPECTED_CONFIG.items():
        if cfg.get(key) != expected:
            mismatches.append({"key": key, "expected": expected, "actual": cfg.get(key)})
    if mismatches:
        blockers.append("BLOCKED_SCANNET_LOCKED_CONFIG_NOT_RECOVERED")

    dashboard = discovery.get("dashboard", {}) or {}
    expected_metrics = {
        "loftr_baseline": {
            "AUC@5": dashboard.get("scannet_baseline_auc5"),
            "AUC@10": dashboard.get("scannet_baseline_auc10"),
            "AUC@20": dashboard.get("scannet_baseline_auc20"),
            "P": dashboard.get("scannet_baseline_P"),
            "MS": dashboard.get("scannet_baseline_MS"),
        },
        "fapmatcher_loftr": {
            "AUC@5": dashboard.get("scannet_fapmatcher_auc5"),
            "AUC@10": dashboard.get("scannet_fapmatcher_auc10"),
            "AUC@20": dashboard.get("scannet_fapmatcher_auc20"),
            "P": dashboard.get("scannet_fapmatcher_P"),
            "MS": dashboard.get("scannet_fapmatcher_MS"),
            "Cand.Red.LoFTRGraph": dashboard.get("scannet_candidate_reduction_loftr_graph"),
            "Cand.Red.Full": dashboard.get("scannet_candidate_reduction_full_space"),
        },
        "eval_pair_count": dashboard.get("scannet_eval_pair_count"),
    }
    if not all(v is not None for v in expected_metrics["loftr_baseline"].values()):
        blockers.append("BLOCKED_SCANNET_FINAL_LEDGER_VALUES_MISSING")
    if not all(v is not None for v in expected_metrics["fapmatcher_loftr"].values()):
        blockers.append("BLOCKED_SCANNET_FINAL_LEDGER_VALUES_MISSING")

    command = (
        "python experiments/fgap_stage37c/run_stage37c_scannet_locked_rerun.py `\n"
        "  --repo_root D:/coding/C/GMTracker `\n"
        "  --outputs_dir outputs `\n"
        "  --discover_artifacts `\n"
        "  --reconstruct_locked_command `\n"
        "  --run_locked_eval_if_ready `\n"
        "  --compare_against_final_ledger `\n"
        "  --strict_no_fabrication `\n"
        "  --strict_no_tuning `\n"
        "  --strict_external_baseline_label `\n"
        "  --output_dir outputs/fgap_stage37c_scannet_locked_rerun\n"
    )

    locked = {
        "baseline": "LoFTR corrected",
        "method": "FAPMatcher-LoFTR",
        "split": "held-out 6 valid ScanNet-mini pairs",
        "benchmark_status": "SCANNET_LOFTR_METRIC_ALIGNED_EXTERNAL_BASELINE",
        "selected_config": cfg,
        "expected_config": EXPECTED_CONFIG,
        "config_mismatches": mismatches,
        "expected_metrics": expected_metrics,
        "paths": selected,
        "blockers": sorted(set(blockers)),
        "locked_config_recovered": not blockers,
        "no_tuning": True,
        "not_original_gmatcher_reproduction": True,
    }
    write_json(stage_dir / "scannet_locked_rerun_config.json", locked)
    write_text(stage_dir / "scannet_locked_rerun_command.md", "```powershell\n" + command + "```\n")
    write_text(
        stage_dir / "command_reconstruction_report.md",
        "# ScanNet Locked Command Reconstruction\n\n"
        f"- locked config recovered: {locked['locked_config_recovered']}\n"
        f"- split: {locked['split']}\n"
        f"- blockers: {', '.join(locked['blockers']) if locked['blockers'] else 'none'}\n"
        f"- config mismatches: {json.dumps(mismatches, indent=2)}\n",
    )
    return locked

