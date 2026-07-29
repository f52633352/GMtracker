from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37d.trackeval_feasibility_audit import write_csv, write_text


def check_hota(output_dir: Path, tool_info: Dict[str, object], format_info: Dict[str, object]) -> Dict[str, object]:
    stage = output_dir / "stage37d_d_hota"
    trackeval_ready = bool(tool_info.get("trackeval_importable") or tool_info.get("trackeval_found"))
    format_ready = bool(format_info.get("core_convertible"))
    rows: List[Dict[str, object]] = []
    metrics: List[Dict[str, object]] = []
    if trackeval_ready and format_ready:
        rows.append({
            "metric": "HOTA/DetA/AssA/LocA",
            "computed": False,
            "reason": "TRACK_EVAL_PRESENT_BUT_AUTOMATED_RUNNER_NOT_CONFIGURED",
            "detail": "A local TrackEval artifact was detected, but this stage does not install or modify evaluator configuration.",
        })
    else:
        reason = "TOOL_UNAVAILABLE" if not trackeval_ready else "FORMAT_UNAVAILABLE"
        rows.append({
            "metric": "HOTA",
            "computed": False,
            "reason": reason,
            "detail": "TrackEval or equivalent HOTA implementation is not importable/found locally." if not trackeval_ready else "MOTChallenge format conversion is unavailable.",
        })
        for metric in ["DetA", "AssA", "LocA"]:
            rows.append({
                "metric": metric,
                "computed": False,
                "reason": reason,
                "detail": "Requires TrackEval/equivalent HOTA implementation.",
            })
    write_csv(stage / "hota_feasibility.csv", rows)
    write_csv(stage / "hota_metrics.csv", metrics)
    write_text(
        stage / "hota_report.md",
        "# HOTA Feasibility\n\n"
        f"- TrackEval ready: {trackeval_ready}\n"
        f"- format ready: {format_ready}\n"
        f"- HOTA computed: false\n"
        f"- reason: {rows[0]['reason']}\n",
    )
    return {"computed": False, "rows": rows, "metrics": metrics, "reason": rows[0]["reason"]}


def write_install_plan(output_dir: Path, tool_info: Dict[str, object]) -> Dict[str, object]:
    stage = output_dir / "stage37d_e_install_plan"
    needed = not bool(tool_info.get("trackeval_importable") or tool_info.get("trackeval_found"))
    plan = (
        "# TrackEval Install/Clone Plan\n\n"
        "- approval needed: true\n"
        "- suggested source: official TrackEval repository, https://github.com/JonathonLuiten/TrackEval\n"
        "- expected action after approval: clone/install into an external tools directory or isolated environment\n"
        "- expected risk: low-to-moderate Python dependency/configuration risk; no protected GMTracker source changes required\n"
        "- system-level install required: no, unless local Python dependencies are missing\n"
        "- this stage did not install or clone anything\n"
    )
    if not needed:
        plan = "# TrackEval Install/Clone Plan\n\nNo install plan needed because a local TrackEval artifact was detected.\n"
    write_text(stage / "trackeval_install_plan.md", plan)
    write_text(stage / "approval_needed.md", "TrackEval install/clone approval needed: " + str(needed).lower() + "\n")
    return {"approval_needed": needed}

