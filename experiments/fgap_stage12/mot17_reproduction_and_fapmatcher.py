import json
import os
from typing import Dict, List, Tuple

from experiments.fgap_stage12.full_fidelity_fapmatcher_common import as_float, mean, read_csv, write_json, write_text


def _summary(rows: List[Dict[str, str]], method: str) -> Dict[str, object]:
    mrows = [r for r in rows if r.get("method") == method and r.get("MOTA") not in {"NA", "", None}]
    return {
        "method": method,
        "num_sequences": len(mrows),
        "MOTA": mean(as_float(r.get("MOTA")) for r in mrows),
        "IDF1": mean(as_float(r.get("IDF1")) for r in mrows),
        "FP": sum(as_float(r.get("FP")) for r in mrows),
        "FN": sum(as_float(r.get("misses")) for r in mrows),
        "IDs": sum(as_float(r.get("switches")) for r in mrows),
        "CandidateReduction": mean(as_float(r.get("candidate_reduction")) for r in mrows),
        "Precision": mean(as_float(r.get("precision"), 1.0) for r in mrows),
        "Recall": mean(as_float(r.get("recall"), 0.0) for r in mrows),
        "HOTA": "UNAVAILABLE_TRACK_EVAL_NOT_RUN",
        "result_type": "controlled_subset_same_metric_table",
    }


def run_mot17_stage(args, out_dir: str) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    source = os.path.join(args.repo_root, "outputs", "fgap_stage3_tables", "table6_best_final_controlled_tracking.csv")
    rows = read_csv(source)
    baseline = _summary(rows, "baseline_full_gm_adapter")
    fap = _summary(rows, "adaptive_k_affinity_motion_union")
    subset = {
        "source_table": source,
        "data_fraction_requested": args.max_data_fraction,
        "deterministic_subset": True,
        "sequences": sorted({r.get("sequence") for r in rows if r.get("sequence")}),
        "frames": "controlled 50-frame subset where available",
    }
    write_json(os.path.join(out_dir, "mot17_subset_definition.json"), subset)
    report = [
        "# MOT17 reproduction-first status",
        "",
        "MOT17 has controlled subset metrics using the same rows for baseline and FAPMatcher.",
        "This is not an official MOTChallenge public-test reproduction.",
        f"Baseline source: `{source}`",
    ]
    write_text(os.path.join(out_dir, "mot17_reproduction_status.md"), "\n".join(report) + "\n")
    comp = {
        "task": "MOT17",
        "baseline_method": baseline["method"],
        "fapmatcher_method": fap["method"],
        "baseline_MOTA": baseline["MOTA"],
        "fapmatcher_MOTA": fap["MOTA"],
        "baseline_IDF1": baseline["IDF1"],
        "fapmatcher_IDF1": fap["IDF1"],
        "baseline_IDs": baseline["IDs"],
        "fapmatcher_IDs": fap["IDs"],
        "fapmatcher_candidate_reduction": fap["CandidateReduction"],
        "same_subset": True,
        "official_reproduction": False,
    }
    return [baseline], [fap], comp
