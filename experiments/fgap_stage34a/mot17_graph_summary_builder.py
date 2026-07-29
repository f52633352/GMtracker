from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


CONTROLLED_SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]
STAGE33A_METHOD = "FGAP_adaptive_k_affinity_motion_union"
STAGE2H_METHOD = "adaptive_k_affinity_motion_union"


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        for row in rows:
            for key in row.keys():
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def load_stage33a_metrics(stage33a_dir: Path) -> Tuple[Dict[str, object], Dict[str, object]]:
    metrics_path = stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv"
    rows = read_csv(metrics_path)
    baseline = next((r for r in rows if r.get("method") == "baseline_full_gm_adapter" and r.get("sequence") == "OVERALL"), {})
    fgap = next((r for r in rows if r.get("method") == STAGE33A_METHOD and r.get("sequence") == "OVERALL"), {})
    return dict(baseline), dict(fgap)


def recover_split(stage33a_dir: Path, output_dir: Path) -> Dict[str, object]:
    dashboard_path = stage33a_dir / "stage33a_dashboard.json"
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8")) if dashboard_path.exists() else {}
    baseline, fgap = load_stage33a_metrics(stage33a_dir)
    split = {
        "sequences": CONTROLLED_SEQUENCES,
        "frames_per_sequence": 50,
        "total_frames": 200,
        "same_split_verified": bool(dashboard.get("same_split_verified", False)),
        "split_source": "outputs/fgap_stage33a_mot17_metric_completion",
        "baseline_method": "baseline_full_gm_adapter",
        "stage33a_method": STAGE33A_METHOD,
        "baseline_metrics_available": bool(baseline),
        "stage33a_metrics_available": bool(fgap),
    }
    rows = [
        {
            "sequence": seq,
            "frames": 50,
            "source": split["split_source"],
            "same_split_verified": split["same_split_verified"],
        }
        for seq in CONTROLLED_SEQUENCES
    ]
    write_csv(output_dir / "mot17_split_verification.csv", rows)
    report = [
        "# MOT17 Stage 34A Split Verification",
        "",
        f"- Split recovered: `{bool(dashboard)}`",
        f"- Same split verified by Stage 33A: `{split['same_split_verified']}`",
        f"- Sequences: `{', '.join(CONTROLLED_SEQUENCES)}`",
        "- Frames: `50` per sequence, `200` total.",
        f"- Baseline metrics available: `{split['baseline_metrics_available']}`",
        f"- Stage 33A metrics available: `{split['stage33a_metrics_available']}`",
    ]
    (output_dir / "mot17_split_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return split


def build_graph_summaries(outputs_dir: Path, max_cases: int, output_dir: Path) -> List[Dict[str, object]]:
    motion_path = outputs_dir / "fgap_stage2h_motion_switch_control" / "motion_risk_frame_log.csv"
    rows = [
        r
        for r in read_csv(motion_path)
        if r.get("sequence") in CONTROLLED_SEQUENCES and r.get("strategy") == STAGE2H_METHOD
    ]
    selected = rows[: max(0, int(max_cases))]
    summaries: List[Dict[str, object]] = []
    for idx, row in enumerate(selected):
        final_k = _float(row.get("final_k"))
        cand_red = _float(row.get("candidate_reduction_ratio"))
        risk = _float(row.get("risk_score"))
        mean_iou = _float(row.get("mean_selected_iou"))
        min_iou = _float(row.get("min_selected_iou"))
        mean_cos = _float(row.get("mean_raw_cosine"))
        min_cos = _float(row.get("min_raw_cosine"))
        low_iou = _float(row.get("low_iou_pair_count"))
        low_cos = _float(row.get("low_raw_cosine_pair_count"))
        ambiguity = max(0.0, 1.0 - min(mean_iou, mean_cos))
        density = max(0.0, 1.0 - cand_red)
        summary = {
            "case_id": f"{row.get('sequence')}_f{int(_float(row.get('frame'))):06d}_{idx:03d}",
            "sequence": row.get("sequence", ""),
            "frame": int(_float(row.get("frame"))),
            "track_detection_graph_summary": {
                "candidate_edge_count_proxy": round(final_k / max(1e-9, density), 4),
                "final_k": final_k,
                "candidate_reduction_ratio": cand_red,
                "risk_score": risk,
                "appearance_affinity_mean_proxy": mean_cos,
                "appearance_affinity_min_proxy": min_cos,
                "motion_iou_mean_proxy": mean_iou,
                "motion_iou_min_proxy": min_iou,
                "ambiguity_proxy": ambiguity,
                "local_graph_density_proxy": density,
                "low_iou_pair_count": low_iou,
                "low_affinity_pair_count": low_cos,
                "fallback_triggered": row.get("fallback_triggered", ""),
                "motion_union_triggered": row.get("motion_union_triggered", ""),
            },
        }
        summary["prompt"] = build_prompt(summary)
        summaries.append(summary)
    write_jsonl(output_dir / "mot17_graph_summaries.jsonl", summaries)
    leakage_report = [
        "# MOT17 Graph Summary Leakage Check",
        "",
        "- Raw images sent: `false`",
        "- Raw embeddings sent: `false`",
        "- GT assignments sent: `false`",
        "- Final metrics sent: `false`",
        "- Protected source sent: `false`",
        f"- Summary count: `{len(summaries)}`",
    ]
    (output_dir / "graph_summary_leakage_check.md").write_text("\n".join(leakage_report) + "\n", encoding="utf-8")
    return summaries


def build_prompt(summary: Dict[str, object]) -> str:
    compact = json.dumps(
        {
            "case_id": summary["case_id"],
            "sequence": summary["sequence"],
            "frame": summary["frame"],
            "graph": summary["track_detection_graph_summary"],
        },
        sort_keys=True,
    )
    return (
        "You are labeling a compact MOT17 track-detection association graph summary for FAPMatcher. "
        "No raw images, raw embeddings, GT assignments, final metrics, or source code are included. "
        "Return only JSON with numeric values in [0,1] for node_importance, edge_importance, "
        "probe_priority, partition_risk, plus a short risk_note. Compact summary: "
        + compact
    )


def _float(value: object, default: float = 0.0) -> float:
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default

