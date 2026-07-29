import os
from typing import Dict, Iterable, List, Tuple

from experiments.fgap_stage14.external_asset_search import list_candidate_scripts, write_csv, write_text


def readiness_rows(cloned_rows: Iterable[Dict[str, object]], task: str) -> List[Dict[str, object]]:
    rows = []
    for row in cloned_rows:
        target = str(row.get("clone_target", ""))
        info = list_candidate_scripts(target)
        rows.append(
            {
                "task": task,
                "repo": row.get("name", ""),
                "clone_status": row.get("clone_status", ""),
                "commit": row.get("commit", ""),
                "main_scripts": info["main_scripts"],
                "requirements": info["requirements"],
                "configs": info["configs"],
                "readmes": info["readmes"],
                "checkpoint_expected": "yes",
                "data_expected": "yes",
                "smoke_ready_without_extra_download": bool(row.get("clone_status") in {"cloned", "already_present"} and info["main_scripts"]),
            }
        )
    return rows


def write_dependency_blockers(path: str, scannet_report: Dict[str, object], threed_report: Dict[str, object]) -> None:
    lines = ["# Dependency and Asset Blockers", ""]
    if scannet_report.get("checkpoint_needed"):
        lines.append("- ScanNet: original baseline checkpoint remains unresolved.")
    if threed_report.get("checkpoint_needed"):
        lines.append("- 3DMatch: GeoTransformer/original checkpoint remains unresolved.")
    if threed_report.get("dataset_approval_needed"):
        lines.append("- 3DMatch: exact PIR labels / overlap assets remain unresolved.")
    lines.append("- No system-level packages were installed in this stage.")
    write_text(path, "\n".join(lines) + "\n")


def write_smoke_plans(out_dir: str, scannet_report: Dict[str, object], threed_report: Dict[str, object]) -> Tuple[str, str, str]:
    scannet_cmd = (
        "python experiments\\fgap_stage14\\run_scannet_baseline_smoke.py "
        "--pairs outputs\\fgap_stage8ij_scannet_recovery\\stage8i_d_valid_pairs\\selected_3pair_ids.txt "
        "--metric_convention outputs\\fgap_stage8ij_scannet_recovery\\stage8i_c_convention_search\\best_convention.json"
    )
    threed_cmd = (
        "python experiments\\fgap_stage14\\run_3dmatch_baseline_smoke.py "
        "--max_pairs 10 --metric_set PIR_proxy,FMR,IR,RR,RRE,RTE"
    )
    scan_lines = ["# ScanNet Minimal Smoke Plan", ""]
    if scannet_report.get("minimal_smoke_ready"):
        scan_lines.append("A minimal ScanNet smoke appears ready once candidate repo dependencies are installed in an isolated environment.")
    else:
        scan_lines.append("Original ScanNet baseline smoke is blocked until original code/checkpoint are available. SuperGlue external-baseline smoke remains available.")
    scan_lines.append("")
    scan_lines.append("Proposed next command:")
    scan_lines.append(f"```powershell\n{scannet_cmd}\n```")
    write_text(os.path.join(out_dir, "scannet_minimal_smoke_plan.md"), "\n".join(scan_lines) + "\n")

    td_lines = ["# 3DMatch Minimal Smoke Plan", ""]
    if threed_report.get("minimal_smoke_ready"):
        td_lines.append("A GeoTransformer/3DMatch smoke appears ready once dependencies are installed in an isolated environment.")
    else:
        td_lines.append("3DMatch baseline smoke is blocked until GeoTransformer/original code, checkpoint, eval scripts, and/or overlap labels are available.")
    td_lines.append("")
    td_lines.append("Proposed next command:")
    td_lines.append(f"```powershell\n{threed_cmd}\n```")
    write_text(os.path.join(out_dir, "threedmatch_minimal_smoke_plan.md"), "\n".join(td_lines) + "\n")

    approvals = [
        "# User Approval Needed",
        "",
        "- Approval to clone/download any additional original ScanNet baseline repository if not already cloned.",
        "- Approval before downloading ScanNet or 3DMatch datasets.",
        "- Approval before downloading checkpoints, especially any checkpoint larger than the configured size cap.",
        "- Approval before installing heavy/system-level dependencies.",
        "",
    ]
    write_text(os.path.join(out_dir, "user_approval_needed.md"), "\n".join(approvals))
    return scannet_cmd, threed_cmd, os.path.join(out_dir, "user_approval_needed.md")
