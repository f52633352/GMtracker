from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

REPO_IMPORT_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_IMPORT_ROOT))

from experiments.fgap_stage30.claim_audit import build_claim_audit, partition_claims  # noqa: E402
from experiments.fgap_stage30.final_experiment_ledger import build_ledger, discover_outputs, write_csv  # noqa: E402
from experiments.fgap_stage30.result_table_builder import build_tables  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 30 final experiment ledger and conservative claim audit.")
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--outputs_dir", required=True)
    parser.add_argument("--include_mot", action="store_true")
    parser.add_argument("--include_scannet", action="store_true")
    parser.add_argument("--include_3dmatch", action="store_true")
    parser.add_argument("--stage29_dir", required=True)
    parser.add_argument("--build_ledger", action="store_true")
    parser.add_argument("--audit_claims", action="store_true")
    parser.add_argument("--build_paper_safe_tables", action="store_true")
    parser.add_argument("--build_blocker_matrix", action="store_true")
    parser.add_argument("--strict_no_fabrication", action="store_true")
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    outputs_dir = (repo_root / args.outputs_dir).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    discovered = discover_outputs(outputs_dir, output_dir / "stage30a_discovery")
    ledger = build_ledger(repo_root, output_dir / "stage30b_ledger") if args.build_ledger else []
    claims = build_claim_audit(output_dir / "stage30c_claim_audit") if args.audit_claims else []
    tables = build_tables(repo_root, output_dir / "stage30d_paper_tables") if args.build_paper_safe_tables else {"paper_safe_tables_created": False}
    blockers = build_blockers(output_dir / "stage30e_blockers") if args.build_blocker_matrix else []
    claim_groups = partition_claims(claims)

    dashboard = {
        "protected_source_diff": protected_source_diff(repo_root),
        "discovered_stage_count": len(discovered),
        "final_ledger_created": bool(ledger),
        "claim_audit_created": bool(claims),
        "paper_safe_tables_created": bool(tables.get("paper_safe_tables_created")),
        "official_benchmark_claims_supported": False,
        "cpu_smoke_claims_supported": "3DMatch CPU-smoke candidate reduction and mixed metric evidence supported",
        "scannet_metric_aligned_claims_supported": "ScanNet LoFTR-backed external-baseline improvement supported",
        "mot_controlled_claims_supported": "MOT17 controlled-subset reduction/metrics available; not official",
        "remaining_blockers": [row["blocker"] for row in blockers],
        "recommended_next_action": [
            "Start paper/table revision using conservative claims.",
            "If stronger 3DMatch claims are needed, separately plan WSL/Linux CUDA official GeoTransformer route and exact PIR labels.",
            "Freeze current evidence if CPU-smoke and external-baseline claims are sufficient.",
        ],
        "claim_groups": claim_groups,
    }
    (output_dir / "stage30_dashboard.json").write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
    write_report(output_dir, dashboard, claim_groups)


def build_blockers(output_dir: Path) -> List[Dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "blocker": "official 3DMatch GeoTransformer CUDA extension",
            "impact": "Prevents official GeoTransformer/3DMatch benchmark claim.",
            "resolution": "Use CUDA-capable Linux/WSL or install supported CUDA/NVCC/MSVC route with approval.",
            "required_for_current_paper_target": "no, if CPU-smoke claims are acceptable",
            "estimated_risk": "high",
        },
        {
            "blocker": "exact PIR labels unavailable",
            "impact": "Prevents exact PIR reporting; PIR remains unavailable rather than proxy.",
            "resolution": "Locate official overlap labels or implement clearly labeled proxy only.",
            "required_for_current_paper_target": "no for CPU-smoke, yes for official-style 3DMatch PIR",
            "estimated_risk": "medium",
        },
        {
            "blocker": "original ScanNet/GMatcher assets unavailable",
            "impact": "Prevents original GMatcher reproduction or improvement claim.",
            "resolution": "Acquire author/original experiment code, checkpoints, configs, and eval scripts.",
            "required_for_current_paper_target": "no, if LoFTR external-baseline framing is acceptable",
            "estimated_risk": "high",
        },
        {
            "blocker": "MOT official benchmark not run",
            "impact": "MOT evidence remains controlled-subset only; HOTA unavailable.",
            "resolution": "Run official MOTChallenge/TrackEval protocol if needed.",
            "required_for_current_paper_target": "depends on desired MOT claim strength",
            "estimated_risk": "medium",
        },
        {
            "blocker": "3DMatch remains CPU-smoke",
            "impact": "No official benchmark/full benchmark/original reproduction claim.",
            "resolution": "Resolve official extension and official evaluation assets.",
            "required_for_current_paper_target": "no, if clearly labeled CPU-smoke",
            "estimated_risk": "medium",
        },
    ]
    write_csv(output_dir / "blocker_matrix.csv", rows)
    lines = ["# Stage 30 Blocker and Next-Action Matrix", ""]
    for row in rows:
        lines.append(f"## {row['blocker']}")
        lines.append(f"- Impact: {row['impact']}")
        lines.append(f"- Resolution: {row['resolution']}")
        lines.append(f"- Required now: {row['required_for_current_paper_target']}")
        lines.append(f"- Risk: {row['estimated_risk']}")
        lines.append("")
    (output_dir / "next_action_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def protected_source_diff(repo_root: Path) -> str:
    proc = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def write_report(output_dir: Path, dashboard: Dict[str, object], claim_groups: Dict[str, List[str]]) -> None:
    lines = [
        "# Stage 30 Final Experiment Ledger and Claim Audit",
        "",
        f"- Protected source diff: `{dashboard['protected_source_diff']}`",
        f"- Discovered dashboards: `{dashboard['discovered_stage_count']}`",
        f"- Final ledger created: `{dashboard['final_ledger_created']}`",
        f"- Claim audit created: `{dashboard['claim_audit_created']}`",
        f"- Paper-safe tables created: `{dashboard['paper_safe_tables_created']}`",
        f"- Official benchmark claims supported: `{dashboard['official_benchmark_claims_supported']}`",
        f"- CPU-smoke claims: {dashboard['cpu_smoke_claims_supported']}",
        f"- ScanNet claims: {dashboard['scannet_metric_aligned_claims_supported']}",
        f"- MOT claims: {dashboard['mot_controlled_claims_supported']}",
        "",
        "## Claim Groups",
    ]
    for group, values in claim_groups.items():
        lines.append(f"- `{group}`: {', '.join(values) if values else 'none'}")
    lines.extend(["", "## Remaining Blockers"])
    for blocker in dashboard["remaining_blockers"]:
        lines.append(f"- {blocker}")
    lines.extend(["", "## Recommended Next Actions"])
    for action in dashboard["recommended_next_action"]:
        lines.append(f"- {action}")
    (output_dir / "stage30_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

