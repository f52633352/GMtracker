import csv
import os
from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_eval import summarize


def write_csv(path: str, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fields, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def add_reduction_summary(summary: Dict[str, object], pair_rows: List[Dict[str, object]]) -> Dict[str, object]:
    out = dict(summary)
    out["Cand.Red.Full"] = float(np.mean([float(r.get("Cand.Red.Full", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["Cand.Red.SGMatch"] = float(np.mean([float(r.get("Cand.Red.SGMatch", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["Cand.Red.Expanded"] = float(np.mean([float(r.get("Cand.Red.Expanded", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["mean_retained_matches"] = float(np.mean([float(r.get("num_matches", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["mean_expanded_candidates"] = float(np.mean([float(r.get("expanded_candidate_count", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    return out


def summarize_expanded(pair_rows: List[Dict[str, object]], superglue_root: str, method: str) -> Dict[str, object]:
    summary = summarize(pair_rows, superglue_root)
    summary["method"] = method
    return add_reduction_summary(summary, pair_rows)


def compare_metric(a: Dict[str, object], b: Dict[str, object], fields=("AUC@20", "P", "MS")) -> bool:
    return any(float(a.get(f, 0.0)) > float(b.get(f, 0.0)) for f in fields)
