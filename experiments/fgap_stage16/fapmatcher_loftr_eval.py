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
                fields.append(key)
                seen.add(key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize_loftr(rows: List[Dict[str, object]], superglue_root: str, method: str) -> Dict[str, object]:
    normalized = []
    for r in rows:
        rr = dict(r)
        if float(rr.get("precision", 0.0)) > 1.0:
            rr["precision"] = float(rr["precision"]) / 100.0
        if float(rr.get("matching_score", 0.0)) > 1.0:
            rr["matching_score"] = float(rr["matching_score"]) / 100.0
        normalized.append(rr)
    out = summarize(normalized, superglue_root)
    out["method"] = method
    for key in ["Cand.Red.LoFTRGraph", "Cand.Red.Full", "Cand.Red.RawMatch"]:
        vals = [float(r.get(key, 0.0)) for r in rows if r.get(key, "") != ""]
        if vals:
            out[key] = float(np.mean(vals))
    return out
