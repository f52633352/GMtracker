from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: List[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or ["status"])
        writer.writeheader()
        writer.writerows(rows)


def apply_mot_patch(stage30_dir: Path, mot_patch: Path, output_dir: Path) -> List[Dict[str, object]]:
    ledger = read_csv(stage30_dir / "stage30b_ledger" / "final_experiment_ledger.csv")
    patch = read_csv(mot_patch)
    patched = patch + [row for row in ledger if row.get("task") != "MOT17"]
    write_csv(output_dir / "final_experiment_ledger_patched.csv", patched)
    lines = ["| task | method | status | key metrics | caveat |", "|---|---|---|---|---|"]
    for row in patched:
        if row.get("task") == "MOT17":
            metrics = f"MOTA {row.get('MOTA')}, IDF1 {row.get('IDF1')}, Cand.Red. {row.get('candidate_reduction')}"
        elif row.get("task") == "ScanNet":
            metrics = f"AUC@20 {row.get('AUC@20')}, P {row.get('P')}, MS {row.get('MS')}, Cand.Red. {row.get('candidate_reduction')}"
        else:
            metrics = f"FMR {row.get('FMR')}, IR {row.get('IR')}, RR {row.get('RR')}, Cand.Red. {row.get('candidate_reduction')}"
        lines.append(f"| {row.get('task')} | {row.get('method')} | {row.get('evaluation_status')} | {metrics} | {row.get('caveat')} |")
    (output_dir / "final_experiment_ledger_patched.md").write_text("# Patched Final Experiment Ledger\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "mot17_patch_application_report.md").write_text(
        "# MOT17 Patch Application\n\n"
        f"- Original ledger rows: `{len(ledger)}`\n"
        f"- MOT patch rows: `{len(patch)}`\n"
        f"- Patched ledger rows: `{len(patched)}`\n"
        "- Stage 30 was not overwritten.\n",
        encoding="utf-8",
    )
    return patched
