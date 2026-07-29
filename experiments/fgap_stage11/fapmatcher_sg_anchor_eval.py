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


def summarize_anchor(pair_rows: List[Dict[str, object]], superglue_root: str, method: str) -> Dict[str, object]:
    out = summarize(pair_rows, superglue_root)
    out["method"] = method
    out["Cand.Red.Full"] = float(np.mean([float(r.get("Cand.Red.Full", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["Cand.Red.SGMatch"] = float(np.mean([float(r.get("Cand.Red.SGMatch", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["Cand.Red.Expanded"] = float(np.mean([float(r.get("Cand.Red.Expanded", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["mean_anchors"] = float(np.mean([float(r.get("num_anchors", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    out["mean_retained_candidates"] = float(np.mean([float(r.get("num_retained_candidates", 0.0)) for r in pair_rows])) if pair_rows else 0.0
    return out


def baseline_summary(stage11b_dir: str, method: str) -> Dict[str, object]:
    rows = read_csv(os.path.join(stage11b_dir, "stage11b_a_sanity_baselines", "sanity_baseline_summary.csv"))
    for row in rows:
        if row.get("method") == method:
            out = {"method": method}
            for k, v in row.items():
                if v == "":
                    continue
                if k == "method":
                    out[k] = v
                else:
                    try:
                        out[k] = float(v)
                    except ValueError:
                        out[k] = v
            return out
    return {"method": method}
