from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
from pathlib import Path
from typing import Dict, List


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def command_available(command: List[str], cwd: Path) -> Dict[str, object]:
    try:
        proc = subprocess.run(command, cwd=str(cwd), text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False, timeout=20)
        return {"available": proc.returncode == 0, "detail": (proc.stdout or proc.stderr).strip()[:300]}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": f"{type(exc).__name__}: {exc}"}


def module_available(module: str) -> Dict[str, object]:
    spec = importlib.util.find_spec(module)
    if spec is None:
        return {"available": False, "detail": "module_spec_not_found"}
    try:
        imported = __import__(module)
        version = getattr(imported, "__version__", "")
        return {"available": True, "detail": str(version)}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "detail": f"{type(exc).__name__}: {exc}"}


def run_runtime_check(repo_root: Path, mot_root: Path, npy_root: Path, stage33a_dir: Path, stage34a_dir: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_rows: List[Dict[str, object]] = []
    for name, command in {
        "git": ["git", "--version"],
        "python": ["python", "--version"],
        "conda": ["conda", "--version"],
    }.items():
        result = command_available(command, repo_root)
        runtime_rows.append({"check": name, "available": result["available"], "detail": result["detail"]})
    for module in ["torch", "scipy", "motmetrics", "numpy", "pandas"]:
        result = module_available(module)
        runtime_rows.append({"check": f"import_{module}", "available": result["available"], "detail": result["detail"]})

    artifact_checks = {
        "repo_root": repo_root,
        "mot_root": mot_root,
        "npy_root": npy_root,
        "stage33a_metrics": stage33a_dir / "stage33a_c_metrics" / "mot17_metric_summary.csv",
        "stage34a_dashboard": stage34a_dir / "stage34a_dashboard.json",
        "stage34a_llm_labels": stage34a_dir / "stage34a_c_llm_teacher" / "mot17_llm_parsed.jsonl",
        "stage34a_student_model": stage34a_dir / "stage34a_d_student" / "student_model.pkl",
        "stage34a_node_forgetting": stage34a_dir / "stage34a_e_forgetting" / "node_forgetting_audit.csv",
        "stage34a_edge_forgetting": stage34a_dir / "stage34a_e_forgetting" / "edge_forgetting_audit.csv",
        "stage34a_node_sensitivity": stage34a_dir / "stage34a_f_sensitivity" / "node_sensitivity.csv",
        "stage34a_partition_config": stage34a_dir / "stage34a_g_partition" / "selected_config.json",
    }
    artifact_rows = [{"artifact": name, "path": str(path), "exists": path.exists()} for name, path in artifact_checks.items()]
    write_csv(output_dir / "old_device_runtime_check.csv", runtime_rows)
    write_csv(output_dir / "old_device_input_artifact_check.csv", artifact_rows)

    missing_runtime = [row["check"] for row in runtime_rows if not row["available"]]
    missing_artifacts = [row["artifact"] for row in artifact_rows if not row["exists"]]
    stage34a_status = {}
    dashboard_path = artifact_checks["stage34a_dashboard"]
    if dashboard_path.exists():
        stage34a_status = json.loads(dashboard_path.read_text(encoding="utf-8"))
    ready = not missing_runtime and not missing_artifacts
    report = [
        "# Stage 38A Old-Device Runtime Check",
        "",
        f"- Runtime ready: `{ready}`",
        f"- Missing runtime checks: `{', '.join(missing_runtime) if missing_runtime else 'none'}`",
        f"- Missing artifacts: `{', '.join(missing_artifacts) if missing_artifacts else 'none'}`",
        f"- Stage34A metric status: `{stage34a_status.get('full_fidelity_mot17_metrics', {}).get('metric_status', 'unknown')}`",
    ]
    (output_dir / "runtime_check_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {
        "runtime_ready": ready,
        "missing_runtime": missing_runtime,
        "missing_artifacts": missing_artifacts,
        "stage34a_dashboard": stage34a_status,
    }

