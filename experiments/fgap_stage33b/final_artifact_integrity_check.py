from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage33b.apply_mot_patch import write_csv


def api_ignored(repo_root: Path) -> bool:
    gi = repo_root / ".gitignore"
    if not gi.exists():
        return False
    return any(line.strip() == "api" for line in gi.read_text(encoding="utf-8", errors="ignore").splitlines())


def contains_key_leak(paths: List[Path]) -> bool:
    for root in paths:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".json", ".csv", ".md", ".txt", ".jsonl"}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                if "sk-" in text or "OPENAI_API_KEY=" in text:
                    return True
    return False


def run_integrity(repo_root: Path, stage29: Path, stage31: Path, stage32: Path, stage33a: Path, mot_patch: Path, output_dir: Path) -> Dict[str, object]:
    checks = [
        ("stage29_dashboard", stage29 / "stage29_dashboard.json"),
        ("stage29_summary_metrics", stage29 / "stage29e_variant_eval" / "variant_summary_metrics.csv"),
        ("stage29_report", stage29 / "stage29_report.md"),
        ("stage31_main_table", stage31 / "final_main_table.md"),
        ("stage31_scannet_table", stage31 / "final_scannet_table.md"),
        ("stage31_3dmatch_table", stage31 / "final_3dmatch_cpu_smoke_table.md"),
        ("stage32_dashboard", stage32 / "stage32_dashboard.json"),
        ("stage33a_dashboard", stage33a / "stage33a_dashboard.json"),
        ("mot_ledger_patch", mot_patch),
    ]
    rows = [{"artifact": name, "path": str(path), "exists": path.exists()} for name, path in checks]
    leak = contains_key_leak([stage29, stage31, stage32, stage33a])
    rows.append({"artifact": "api_key_leak_in_final_outputs", "path": "stage29/stage31/stage32/stage33a", "exists": not leak})
    rows.append({"artifact": "api_ignored_by_git", "path": str(repo_root / ".gitignore"), "exists": api_ignored(repo_root)})
    write_csv(output_dir / "artifact_integrity_check.csv", rows)
    passed = all(str(row["exists"]).lower() == "true" for row in rows)
    (output_dir / "artifact_integrity_report.md").write_text(
        "# Artifact Integrity Check\n\n"
        f"- Passed: `{passed}`\n"
        f"- API key leak detected: `{leak}`\n"
        f"- `api` ignored by git: `{api_ignored(repo_root)}`\n",
        encoding="utf-8",
    )
    return {"passed": passed, "leak": leak, "api_ignored": api_ignored(repo_root)}
