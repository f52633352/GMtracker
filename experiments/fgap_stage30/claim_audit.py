from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

from experiments.fgap_stage30.final_experiment_ledger import write_csv


def build_claim_audit(output_dir: Path) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        claim("FAPMatcher reduces candidate space", "SUPPORTED", "ScanNet LoFTR and 3DMatch CPU-smoke use retained IDs/candidate reduction; MOT controlled subset also has reduction markers."),
        claim("FAPMatcher preserves matching/tracking quality", "WEAK_SUPPORTED", "Supported in ScanNet and mixed 3DMatch CPU-smoke; MOT controlled subset is small and IDF1 slightly lower overall."),
        claim("FAPMatcher improves matching quality", "WEAK_SUPPORTED", "ScanNet held-out LoFTR external baseline improves AUC/P/MS; 3DMatch all-pair CPU-smoke has small mixed gains only."),
        claim("LLM/Student has causal effect", "SUPPORTED", "3DMatch Stage 29 retained IDs differ due to LLM/Student; Stage 26/27 traced causal retained-ID changes."),
        claim("LLM/Student improves metrics", "WEAK_SUPPORTED", "3DMatch all-pair CPU-smoke improves IR/RTE slightly vs local proxy but worsens RRE; conservative mixed claim only."),
        claim("Forgetting sensitivity is useful", "WEAK_SUPPORTED", "Used in ScanNet and 3DMatch pipelines, but ablation strength varies and CPU-smoke/external-baseline caveats apply."),
        claim("ScanNet metric-aligned improvement is supported", "SUPPORTED", "Stage 19 LoFTR vs FAPMatcher-LoFTR same held-out split improves AUC@5/10/20, P, and MS with reduction."),
        claim("3DMatch CPU-smoke candidate reduction is supported", "SUPPORTED", "Stage 29 all 80 recovered pairs has fresh retained-ID metrics and ~60% candidate reduction."),
        claim("3DMatch official benchmark is reproduced", "NOT_ALLOWED", "Official CUDA extension/full benchmark/exact PIR are unavailable."),
        claim("Original GMatcher / GeoTransformer official reproduction is achieved", "NOT_ALLOWED", "Stage 17/18 did not find original ScanNet/3DMatch tracks; GeoTransformer route is CPU-smoke adapter."),
        claim("SOTA is achieved", "NOT_ALLOWED", "No official benchmark or SOTA comparison protocol is available."),
        claim("Full benchmark evaluation is complete", "NOT_ALLOWED", "MOT is controlled subset; ScanNet is mini external baseline; 3DMatch is CPU-smoke local recovered pairs."),
    ]
    write_csv(output_dir / "claim_audit_matrix.csv", rows)
    report = ["# Stage 30 Claim Audit", ""]
    for row in rows:
        report.append(f"- **{row['claim']}**: `{row['classification']}` — {row['reason']}")
    report.append("")
    report.append("Conservative override: Stage 29 is reported as `MIXED_CPU_SMOKE`, not `STRONG_CPU_SMOKE`, despite the generated Stage 29 claim matrix.")
    (output_dir / "claim_audit_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return rows


def claim(name: str, classification: str, reason: str) -> Dict[str, object]:
    return {"claim": name, "classification": classification, "reason": reason}


def partition_claims(rows: Iterable[Dict[str, object]]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {"SUPPORTED": [], "WEAK_SUPPORTED": [], "BLOCKED": [], "NOT_ALLOWED": []}
    for row in rows:
        out.setdefault(str(row["classification"]), []).append(str(row["claim"]))
    return out

