from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37f.trackeval_install_or_import import write_csv, write_text


def run_hota_if_ready(output_dir: Path, tool: Dict[str, object], converted: Dict[str, object]) -> Dict[str, object]:
    stage = output_dir / "stage37f_c_hota"
    if not tool.get("ready"):
        blocker = tool.get("blocker", "TRACK_EVAL_IMPORT_FAILED")
        write_csv(stage / "hota_metrics.csv", [])
        write_text(stage / "hota_blocker_report.md", f"HOTA not computed: {blocker}\n")
        return {"computed": False, "blocker": blocker, "metrics": []}
    if not converted.get("converted"):
        write_csv(stage / "hota_metrics.csv", [])
        write_text(stage / "hota_blocker_report.md", "HOTA not computed: FORMAT_CONVERSION_FAILED\n")
        return {"computed": False, "blocker": "FORMAT_CONVERSION_FAILED", "metrics": []}
    repo = Path(str(tool.get("path", "")))
    script = repo / "scripts" / "run_mot_challenge.py"
    if not script.exists():
        return _run_hota_via_api(stage, tool, converted)
    out_folder = stage / "trackeval_output"
    cmd = [
        sys.executable, str(script),
        "--GT_FOLDER", str(converted["gt_folder"]),
        "--TRACKERS_FOLDER", str(converted["trackers_folder"]),
        "--OUTPUT_FOLDER", str(out_folder),
        "--BENCHMARK", "MOT17",
        "--SPLIT_TO_EVAL", "train",
        "--SEQMAP_FILE", str(converted["seqmap"]),
        "--TRACKERS_TO_EVAL", *converted["methods"],
        "--METRICS", "HOTA",
        "--USE_PARALLEL", "False",
        "--PRINT_RESULTS", "False",
        "--PLOT_CURVES", "False",
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=240)
    write_text(stage / "trackeval_run_log.txt", "COMMAND:\n" + " ".join(cmd) + "\n\nSTDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr)
    if proc.returncode != 0:
        write_csv(stage / "hota_metrics.csv", [])
        write_text(stage / "hota_blocker_report.md", "HOTA not computed: TRACK_EVAL_RUN_FAILED\n")
        return {"computed": False, "blocker": "TRACK_EVAL_RUN_FAILED", "metrics": []}
    # TrackEval writes several summary formats depending on version. Keep discovery conservative.
    metrics: List[Dict[str, object]] = []
    for file in out_folder.rglob("*.txt"):
        text = file.read_text(encoding="utf-8", errors="ignore")
        if "HOTA" in text:
            metrics.append({"file": str(file), "raw_summary": text[:2000]})
    write_csv(stage / "hota_metrics.csv", metrics)
    if not metrics:
        write_text(stage / "hota_blocker_report.md", "HOTA run completed but no parseable HOTA summary was found.\n")
        return {"computed": False, "blocker": "TRACK_EVAL_OUTPUT_PARSE_FAILED", "metrics": []}
    return {"computed": True, "blocker": "", "metrics": metrics}


def _run_hota_via_api(stage: Path, tool: Dict[str, object], converted: Dict[str, object]) -> Dict[str, object]:
    pkg_path = Path(str(tool.get("path", "")))
    if str(pkg_path) not in sys.path:
        sys.path.insert(0, str(pkg_path))
    try:
        import trackeval  # type: ignore
        from trackeval.datasets import MotChallenge2DBox  # type: ignore
        from trackeval.metrics import HOTA  # type: ignore
    except Exception as exc:
        write_csv(stage / "hota_metrics.csv", [])
        write_text(stage / "hota_blocker_report.md", f"HOTA not computed: TRACK_EVAL_API_IMPORT_FAILED\n{exc}\n")
        return {"computed": False, "blocker": "TRACK_EVAL_API_IMPORT_FAILED", "metrics": []}

    try:
        eval_config = trackeval.Evaluator.get_default_eval_config()
        eval_config.update({
            "PRINT_RESULTS": False,
            "PRINT_ONLY_COMBINED": True,
            "PRINT_CONFIG": False,
            "TIME_PROGRESS": False,
            "DISPLAY_LESS_PROGRESS": True,
            "OUTPUT_SUMMARY": True,
            "OUTPUT_DETAILED": True,
            "PLOT_CURVES": False,
            "BREAK_ON_ERROR": True,
        })
        dataset_config = MotChallenge2DBox.get_default_dataset_config()
        dataset_config.update({
            "GT_FOLDER": str(converted["gt_folder"]),
            "TRACKERS_FOLDER": str(converted["trackers_folder"]),
            "OUTPUT_FOLDER": str(stage / "trackeval_output"),
            "TRACKERS_TO_EVAL": converted["methods"],
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
            "SEQMAP_FILE": str(converted["seqmap"]),
            "SKIP_SPLIT_FOL": False,
            "DO_PREPROC": False,
            "PRINT_CONFIG": False,
        })
        evaluator = trackeval.Evaluator(eval_config)
        dataset = MotChallenge2DBox(dataset_config)
        hota = HOTA()
        evaluator.evaluate([dataset], [hota], show_progressbar=False)
    except Exception as exc:
        write_csv(stage / "hota_metrics.csv", [])
        write_text(stage / "hota_blocker_report.md", f"HOTA not computed: TRACK_EVAL_API_RUN_FAILED\n{exc}\n")
        return {"computed": False, "blocker": "TRACK_EVAL_API_RUN_FAILED", "metrics": []}

    metrics: List[Dict[str, object]] = []
    for file in (stage / "trackeval_output").rglob("*summary*.txt"):
        text = file.read_text(encoding="utf-8", errors="ignore")
        if "HOTA" in text:
            metrics.append({"file": str(file), "raw_summary": text[:2000]})
    write_csv(stage / "hota_metrics.csv", metrics)
    if not metrics:
        write_text(stage / "hota_blocker_report.md", "HOTA API run completed but no parseable HOTA summary was found.\n")
        return {"computed": False, "blocker": "TRACK_EVAL_OUTPUT_PARSE_FAILED", "metrics": []}
    write_text(stage / "hota_blocker_report.md", "HOTA computed via TrackEval API fallback.\n")
    return {"computed": True, "blocker": "", "metrics": metrics}
