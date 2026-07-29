import argparse
import csv
import os
from typing import Dict, Iterable, List, Optional, Sequence


NA = "NA"
BEST_STRATEGY = "adaptive_k_affinity_motion_union"
BASELINE = "baseline_full_gm_adapter"
COMPLETED_SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]
ATTEMPTED_SEQUENCES = ["MOT17-02", "MOT17-04", "MOT17-05", "MOT17-09", "MOT17-10", "MOT17-11", "MOT17-13"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: str, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_text(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def to_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text == NA:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return NA
    return f"{value:.{digits}f}"


def mean(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean) / len(clean)


def sum_values(values: Iterable[Optional[float]]) -> Optional[float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return None
    return sum(clean)


def by_sequence(rows: Sequence[Dict[str, str]], strategy: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for row in rows:
        if strategy is not None and row.get("strategy") != strategy:
            continue
        seq = row.get("sequence")
        if seq and seq != "OVERALL":
            out[seq] = row
    return out


def row_for_sequence(rows: Sequence[Dict[str, str]], sequence: str, strategy: str) -> Optional[Dict[str, str]]:
    for row in rows:
        if row.get("sequence") == sequence and row.get("strategy") == strategy:
            return row
    return None


def load_stage2h(output_root: str) -> Dict[str, List[Dict[str, str]]]:
    folder = os.path.join(output_root, "fgap_stage2h_motion_switch_control")
    return {
        "metrics": read_csv(os.path.join(folder, "strategy_metric_results.csv")),
        "comparison": read_csv(os.path.join(folder, "strategy_metric_comparison.csv")),
        "safety": read_csv(os.path.join(folder, "pruning_safety_summary.csv")),
        "risk": read_csv(os.path.join(folder, "motion_risk_frame_log.csv")),
    }


def load_single_sequence(folder: str) -> Dict[str, List[Dict[str, str]]]:
    return {
        "metrics": read_csv(os.path.join(folder, "strategy_metric_results.csv")),
        "comparison": read_csv(os.path.join(folder, "strategy_metric_comparison.csv")),
        "safety": read_csv(os.path.join(folder, "pruning_safety_summary.csv")),
        "risk": read_csv(os.path.join(folder, "motion_risk_frame_log.csv")),
    }


def metric_fields() -> List[str]:
    return [
        "method",
        "sequence",
        "frames_evaluated",
        "MOTA",
        "IDF1",
        "IDP",
        "IDR",
        "precision",
        "recall",
        "FP",
        "misses",
        "switches",
        "fragmentations",
    ]


def normalize_metric_row(row: Optional[Dict[str, str]], method: str, sequence: str) -> Dict[str, object]:
    if not row:
        return {field: NA for field in metric_fields()} | {"method": method, "sequence": sequence}
    return {
        "method": method,
        "sequence": sequence,
        "frames_evaluated": row.get("frames_evaluated", NA),
        "MOTA": row.get("MOTA", NA),
        "IDF1": row.get("IDF1", NA),
        "IDP": row.get("IDP", NA),
        "IDR": row.get("IDR", NA),
        "precision": row.get("precision", NA),
        "recall": row.get("recall", NA),
        "FP": row.get("FP", NA),
        "misses": row.get("misses", NA),
        "switches": row.get("switches", NA),
        "fragmentations": row.get("fragmentations", NA),
    }


def aggregate_metric_rows(rows: Sequence[Dict[str, object]], method: str, sequence: str = "OVERALL") -> Dict[str, object]:
    method_rows = [row for row in rows if row.get("method") == method and row.get("sequence") in COMPLETED_SEQUENCES]
    averaged = ["MOTA", "IDF1", "IDP", "IDR", "precision", "recall"]
    summed = ["FP", "misses", "switches", "fragmentations", "frames_evaluated"]
    out: Dict[str, object] = {"method": method, "sequence": sequence}
    for key in averaged:
        out[key] = fmt(mean(to_float(row.get(key)) for row in method_rows), 10)
    for key in summed:
        total = sum_values(to_float(row.get(key)) for row in method_rows)
        out[key] = fmt(total, 1) if total is not None else NA
    return out


def build_metric_outputs(stage2h: Dict[str, List[Dict[str, str]]], singles: Dict[str, Dict[str, List[Dict[str, str]]]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for seq in ATTEMPTED_SEQUENCES:
        if seq in {"MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"}:
            source = stage2h["metrics"]
        else:
            source = singles.get(seq, {}).get("metrics", [])
        rows.append(normalize_metric_row(row_for_sequence(source, seq, BASELINE), BASELINE, seq))
        rows.append(normalize_metric_row(row_for_sequence(source, seq, BEST_STRATEGY), BEST_STRATEGY, seq))
    rows.append(aggregate_metric_rows(rows, BASELINE))
    rows.append(aggregate_metric_rows(rows, BEST_STRATEGY))
    return rows


def build_comparison_outputs(metric_rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    by_method_seq = {(row.get("method"), row.get("sequence")): row for row in metric_rows}
    for seq in ATTEMPTED_SEQUENCES + ["OVERALL"]:
        b = by_method_seq.get((BASELINE, seq))
        f = by_method_seq.get((BEST_STRATEGY, seq))
        if not b or not f or b.get("MOTA") == NA or f.get("MOTA") == NA:
            rows.append({
                "sequence": seq,
                "dMOTA": NA,
                "dIDF1": NA,
                "dSwitches": NA,
                "dMisses": NA,
                "dFP": NA,
                "interpretation": "runtime_blocked_no_metrics" if seq == "MOT17-04" else "missing_metrics",
            })
            continue
        d_mota = to_float(f.get("MOTA")) - to_float(b.get("MOTA"))
        d_idf1 = to_float(f.get("IDF1")) - to_float(b.get("IDF1"))
        d_sw = to_float(f.get("switches")) - to_float(b.get("switches"))
        d_miss = to_float(f.get("misses")) - to_float(b.get("misses"))
        d_fp = to_float(f.get("FP")) - to_float(b.get("FP"))
        if seq == "OVERALL":
            interp = "completed_six_aggregate;MOT17-04_runtime_blocked"
        elif d_idf1 is not None and d_idf1 < -0.01:
            interp = "regressed_IDF1"
        elif d_sw is not None and d_sw > 2:
            interp = "switches_increased"
        elif d_mota is not None and abs(d_mota) <= 0.002 and d_idf1 is not None and abs(d_idf1) <= 0.002:
            interp = "approximately_tied"
        else:
            interp = "mixed"
        rows.append({
            "sequence": seq,
            "dMOTA": fmt(d_mota, 10),
            "dIDF1": fmt(d_idf1, 10),
            "dSwitches": fmt(d_sw, 1),
            "dMisses": fmt(d_miss, 1),
            "dFP": fmt(d_fp, 1),
            "interpretation": interp,
        })
    return rows


def safety_fields() -> List[str]:
    return [
        "sequence",
        "candidate_reduction",
        "component_cost_reduction",
        "invariant_pass_rate",
        "repair_rate",
        "fallback_rate",
        "NaN_count",
        "Inf_count",
        "baseline_agreement",
    ]


def normalize_safety_row(row: Optional[Dict[str, str]], sequence: str) -> Dict[str, object]:
    if not row:
        return {field: NA for field in safety_fields()} | {"sequence": sequence}
    return {
        "sequence": sequence,
        "candidate_reduction": row.get("candidate_reduction_ratio", NA),
        "component_cost_reduction": row.get("component_cost_reduction_ratio", NA),
        "invariant_pass_rate": row.get("invariant_pass_rate", NA),
        "repair_rate": row.get("repair_frame_rate", NA),
        "fallback_rate": row.get("fallback_frame_rate", NA),
        "NaN_count": row.get("NaN_count", NA),
        "Inf_count": row.get("Inf_count", NA),
        "baseline_agreement": row.get("baseline_agreement", NA),
    }


def build_safety_outputs(stage2h: Dict[str, List[Dict[str, str]]], singles: Dict[str, Dict[str, List[Dict[str, str]]]]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for seq in ATTEMPTED_SEQUENCES:
        source = stage2h["safety"] if seq in {"MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"} else singles.get(seq, {}).get("safety", [])
        rows.append(normalize_safety_row(row_for_sequence(source, seq, BEST_STRATEGY), seq))
    completed = [row for row in rows if row["sequence"] in COMPLETED_SEQUENCES]
    rows.append({
        "sequence": "OVERALL",
        "candidate_reduction": fmt(mean(to_float(row.get("candidate_reduction")) for row in completed), 10),
        "component_cost_reduction": fmt(mean(to_float(row.get("component_cost_reduction")) for row in completed), 10),
        "invariant_pass_rate": fmt(mean(to_float(row.get("invariant_pass_rate")) for row in completed), 10),
        "repair_rate": fmt(mean(to_float(row.get("repair_rate")) for row in completed), 10),
        "fallback_rate": fmt(mean(to_float(row.get("fallback_rate")) for row in completed), 10),
        "NaN_count": fmt(sum_values(to_float(row.get("NaN_count")) for row in completed), 1),
        "Inf_count": fmt(sum_values(to_float(row.get("Inf_count")) for row in completed), 1),
        "baseline_agreement": fmt(mean(to_float(row.get("baseline_agreement")) for row in completed), 10),
    })
    return rows


def write_remaining_outputs(out_dir: str, singles: Dict[str, Dict[str, List[Dict[str, str]]]]) -> None:
    ensure_dir(out_dir)
    metric_rows = []
    comparison_rows = []
    safety_rows = []
    risk_rows = []
    for seq in ["MOT17-04", "MOT17-11", "MOT17-13"]:
        data = singles.get(seq, {})
        if seq == "MOT17-04":
            metric_rows.extend([
                {"strategy": BASELINE, "sequence": seq, "MOTA": NA, "IDF1": NA, "IDP": NA, "IDR": NA, "precision": NA, "recall": NA, "FP": NA, "misses": NA, "switches": NA, "fragmentations": NA, "frames_evaluated": NA},
                {"strategy": BEST_STRATEGY, "sequence": seq, "MOTA": NA, "IDF1": NA, "IDP": NA, "IDR": NA, "precision": NA, "recall": NA, "FP": NA, "misses": NA, "switches": NA, "fragmentations": NA, "frames_evaluated": NA},
            ])
            comparison_rows.append({
                "sequence": seq,
                "strategy": BEST_STRATEGY,
                "baseline_MOTA": NA,
                "strategy_MOTA": NA,
                "delta_MOTA": NA,
                "baseline_IDF1": NA,
                "strategy_IDF1": NA,
                "delta_IDF1": NA,
                "baseline_switches": NA,
                "strategy_switches": NA,
                "delta_switches": NA,
                "baseline_misses": NA,
                "strategy_misses": NA,
                "delta_misses": NA,
            })
            safety_rows.append({"strategy": BEST_STRATEGY, "sequence": seq, "candidate_reduction_ratio": NA, "component_cost_reduction_ratio": NA, "invariant_pass_rate": NA, "strict_assignment_subset_rate": NA, "repair_frame_rate": NA, "fallback_frame_rate": NA, "mean_final_k": NA, "mean_risk_score": NA, "high_risk_frame_rate": NA, "mean_selected_iou": NA, "min_selected_iou": NA, "low_iou_selected_pair_count": NA, "mean_raw_cosine": NA, "min_raw_cosine": NA, "NaN_count": NA, "Inf_count": NA, "baseline_agreement": NA})
            continue
        metric_rows.extend(data.get("metrics", []))
        comparison_rows.extend(data.get("comparison", []))
        safety_rows.extend(data.get("safety", []))
        risk_rows.extend(data.get("risk", []))
    write_csv(os.path.join(out_dir, "strategy_metric_results.csv"), metric_rows, ["strategy", "sequence", "MOTA", "IDF1", "IDP", "IDR", "precision", "recall", "FP", "misses", "switches", "fragmentations", "frames_evaluated"])
    write_csv(os.path.join(out_dir, "strategy_metric_comparison.csv"), comparison_rows, ["sequence", "strategy", "baseline_MOTA", "strategy_MOTA", "delta_MOTA", "baseline_IDF1", "strategy_IDF1", "delta_IDF1", "baseline_switches", "strategy_switches", "delta_switches", "baseline_misses", "strategy_misses", "delta_misses"])
    if safety_rows:
        write_csv(os.path.join(out_dir, "pruning_safety_summary.csv"), safety_rows, list(safety_rows[0].keys()))
    if risk_rows:
        write_csv(os.path.join(out_dir, "motion_risk_frame_log.csv"), risk_rows, list(risk_rows[0].keys()))


def markdown_table(rows: Sequence[Dict[str, object]], fields: Sequence[str]) -> str:
    header = "| " + " | ".join(fields) + " |"
    sep = "| " + " | ".join(["---"] * len(fields)) + " |"
    body = ["| " + " | ".join(str(row.get(field, NA)) for field in fields) + " |" for row in rows]
    return "\n".join([header, sep] + body)


def write_reports(remaining_dir: str, all7_dir: str, metric_rows: List[Dict[str, object]], comparison_rows: List[Dict[str, object]], safety_rows: List[Dict[str, object]]) -> None:
    remaining_comparison = [row for row in comparison_rows if row["sequence"] in {"MOT17-04", "MOT17-11", "MOT17-13"}]
    remaining_safety = [row for row in safety_rows if row["sequence"] in {"MOT17-04", "MOT17-11", "MOT17-13"}]
    remaining_text = f"""# Stage 3B Remaining Sequences Report

This is a controlled internal MOT-style evaluation, not an official MOTChallenge benchmark result.

## Commands Run

The combined remaining-sequence command timed out after 30 minutes. MOT17-04 was then attempted separately at 50, 30, and 10 frames and still timed out. MOT17-11 and MOT17-13 completed at 50 frames each:

```powershell
python experiments\\fgap_stage2\\run_stage2h_motion_switch_control.py --mot_root D:\\coding\\C\\MOT17\\train --npy_root npytrain_gt --sequences MOT17-11 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\\fgap_stage3b_remaining_sequences_MOT17-11
python experiments\\fgap_stage2\\run_stage2h_motion_switch_control.py --mot_root D:\\coding\\C\\MOT17\\train --npy_root npytrain_gt --sequences MOT17-13 --max_frames 50 --max_age 100 --n_init 1 --operator mean_mask --reid_thr -1.1 --checkpoint_policy sequence_aware --strategies adaptive_k_affinity_motion_union --base_k 2 --max_k 4 --gamma_iou 0.25 --low_iou_threshold 0.01 --low_raw_cosine_threshold 0.30 --low_affinity_margin 0.03 --low_score_margin 0.03 --output_dir outputs\\fgap_stage3b_remaining_sequences_MOT17-13
```

Original GMTracker source files were not modified.

## Checkpoints

Static sequences use `experiments\\static\\params\\0001\\fold2`; moving sequences use `experiments\\moving\\params\\0001\\fold2`.

## Metric Deltas

{markdown_table(remaining_comparison, ["sequence", "dMOTA", "dIDF1", "dSwitches", "dMisses", "dFP", "interpretation"])}

## Pruning Safety

{markdown_table(remaining_safety, ["sequence", "candidate_reduction", "invariant_pass_rate", "repair_rate", "fallback_rate", "NaN_count", "Inf_count", "baseline_agreement"])}

## Conclusion

MOT17-11 completed cleanly and improved IDF1, but increased switches by 4. MOT17-13 completed cleanly but regressed IDF1 and switches. MOT17-04 remains runtime-blocked in this environment, so the remaining-sequence pass is incomplete.
"""
    write_text(os.path.join(remaining_dir, "stage3b_remaining_sequences_report.md"), remaining_text)

    overall = [row for row in comparison_rows if row["sequence"] == "OVERALL"]
    all7_text = f"""# Stage 3B All-Seven Attempted Summary

This report aggregates the completed Stage 2H four-sequence run with the completed Stage 3B MOT17-11 and MOT17-13 runs. MOT17-04 was attempted but is runtime-blocked, so the OVERALL row is a completed-six aggregate, not a complete seven-sequence result.

This is a controlled internal MOT-style evaluation using labeled GT feature files and the experimental tracker path. It is not an official MOTChallenge benchmark result.

## Source Folders

- Previous four-sequence results: `outputs/fgap_stage2h_motion_switch_control/`
- New MOT17-11 results: `outputs/fgap_stage3b_remaining_sequences_MOT17-11/`
- New MOT17-13 results: `outputs/fgap_stage3b_remaining_sequences_MOT17-13/`
- MOT17-04: runtime-blocked after combined, 50-frame, 30-frame, and 10-frame attempts.

## Per-Sequence Deltas

{markdown_table(comparison_rows, ["sequence", "dMOTA", "dIDF1", "dSwitches", "dMisses", "dFP", "interpretation"])}

## Pruning Summary

{markdown_table(safety_rows, ["sequence", "candidate_reduction", "component_cost_reduction", "invariant_pass_rate", "repair_rate", "fallback_rate", "NaN_count", "Inf_count", "baseline_agreement"])}

## Overall Completed-Six Result

{markdown_table(overall, ["sequence", "dMOTA", "dIDF1", "dSwitches", "dMisses", "dFP", "interpretation"])}

## Conclusion

`adaptive_k_affinity_motion_union` remains numerically safe on the completed sequences: invariants pass, repair/fallback rates stay at zero, and NaN/Inf counts are zero. The metric behavior is mixed after adding MOT17-11 and MOT17-13: MOT17-11 improves IDF1, while MOT17-13 shows a notable switch and IDF1 regression. Because MOT17-04 is runtime-blocked and MOT17-13 regresses, the final paper claim should not be upgraded to a complete seven-sequence stability claim.

Recommended wording: FGAP preserves controlled MOT-style metrics on the original four-sequence validation subset while reducing candidate space, and additional completed sequences show clean invariants but mixed tracking metric behavior. These results remain controlled internal results, not official MOTChallenge benchmark results.
"""
    write_text(os.path.join(all7_dir, "stage3b_all7_report.md"), all7_text)


def append_note(path: str, title: str, body: str) -> None:
    existing = read_text(path)
    marker = f"## {title}"
    if marker in existing:
        return
    write_text(path, existing.rstrip() + f"\n\n{marker}\n\n{body.rstrip()}\n")


def update_stage3_tables(stage3_dir: str, metric_rows: List[Dict[str, object]], comparison_rows: List[Dict[str, object]], safety_rows: List[Dict[str, object]]) -> None:
    write_csv(
        os.path.join(stage3_dir, "table6_best_final_controlled_tracking_all7.csv"),
        metric_rows,
        metric_fields(),
    )
    append_note(
        os.path.join(stage3_dir, "stage3_results_digest.md"),
        "Stage 3B Attempted Seven-Sequence Extension",
        "The Stage 3B extension completed MOT17-11 and MOT17-13 but MOT17-04 was runtime-blocked even at 10 frames. The completed-six aggregate should be reported separately from the original four-sequence Stage 2H result. MOT17-13 shows a switch/IDF1 regression, so the paper-ready claim should remain cautious and subset-specific rather than upgraded to a complete seven-sequence stability claim.",
    )
    append_note(
        os.path.join(stage3_dir, "claim_safety_notes.md"),
        "Stage 3B Claim Update",
        "Safe: report the original four-sequence controlled result and the attempted seven-sequence extension as separate findings. Safe: state that MOT17-11 and MOT17-13 retained clean invariants and no NaN/Inf. Unsafe: claim stable tracking metrics on all seven MOT17 train labeled sequences, because MOT17-04 is runtime-blocked and MOT17-13 regresses.",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_root", default="outputs")
    parser.add_argument("--remaining_output_dir", default=os.path.join("outputs", "fgap_stage3b_remaining_sequences"))
    parser.add_argument("--all7_output_dir", default=os.path.join("outputs", "fgap_stage3b_all7_summary"))
    parser.add_argument("--stage3_tables_dir", default=os.path.join("outputs", "fgap_stage3_tables"))
    args = parser.parse_args()

    stage2h = load_stage2h(args.outputs_root)
    singles = {
        "MOT17-04": {"metrics": [], "comparison": [], "safety": [], "risk": []},
        "MOT17-11": load_single_sequence(os.path.join(args.outputs_root, "fgap_stage3b_remaining_sequences_MOT17-11")),
        "MOT17-13": load_single_sequence(os.path.join(args.outputs_root, "fgap_stage3b_remaining_sequences_MOT17-13")),
    }

    write_remaining_outputs(args.remaining_output_dir, singles)

    metric_rows = build_metric_outputs(stage2h, singles)
    comparison_rows = build_comparison_outputs(metric_rows)
    safety_rows = build_safety_outputs(stage2h, singles)

    write_csv(os.path.join(args.all7_output_dir, "all7_metric_results.csv"), metric_rows, metric_fields())
    write_csv(os.path.join(args.all7_output_dir, "all7_metric_comparison.csv"), comparison_rows, ["sequence", "dMOTA", "dIDF1", "dSwitches", "dMisses", "dFP", "interpretation"])
    write_csv(os.path.join(args.all7_output_dir, "all7_pruning_summary.csv"), safety_rows, safety_fields())
    write_reports(args.remaining_output_dir, args.all7_output_dir, metric_rows, comparison_rows, safety_rows)
    update_stage3_tables(args.stage3_tables_dir, metric_rows, comparison_rows, safety_rows)

    print({
        "completed_sequences": COMPLETED_SEQUENCES,
        "runtime_blocked": ["MOT17-04"],
        "all7_output_dir": args.all7_output_dir,
        "remaining_output_dir": args.remaining_output_dir,
    })


if __name__ == "__main__":
    main()
