from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage42_server_handoff.server_asset_audit import OFFICIAL_EXP, audit_assets
from experiments.fgap_stage42_server_handoff.server_env_audit import audit_environment, default_layout


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_logged(cmd: List[str], cwd: Path, log_path: Path, env: Dict[str, str]) -> Dict[str, object]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        proc = subprocess.run(cmd, cwd=str(cwd), text=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    return {"cmd": cmd, "cwd": str(cwd), "log": str(log_path), "returncode": proc.returncode, "ok": proc.returncode == 0}


def run_baseline(output_root: Path, geotransformer_root: Path, threedmatch_root: Path, cuda_devices: str) -> Dict[str, object]:
    env_audit = audit_environment(output_root, geotransformer_root)
    asset_audit = audit_assets(output_root, geotransformer_root, threedmatch_root)
    blockers = env_audit["blockers"] + asset_audit["blockers"]
    stage = output_root / "official_geotransformer_baseline"
    if blockers:
        result = {"status": "BLOCKED_PREREQUISITES", "blockers": blockers, "commands_run": []}
        write_json(stage / "baseline_run_status.json", result)
        (stage / "baseline_run_report.md").parent.mkdir(parents=True, exist_ok=True)
        (stage / "baseline_run_report.md").write_text(
            "# GeoTransformer Official Baseline\n\nOfficial baseline was not run because prerequisites are blocked.\n\n"
            + "\n".join(f"- `{b}`" for b in blockers)
            + "\n",
            encoding="utf-8",
        )
        return result
    exp_dir = geotransformer_root / OFFICIAL_EXP
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    logs = stage / "raw_logs"
    test_cmd = ["python", "test.py", "--snapshot=../../weights/geotransformer-3dmatch.pth.tar", "--benchmark=3DMatch"]
    eval_cmd = ["python", "eval.py", "--benchmark=3DMatch", "--method=lgr"]
    test_res = run_logged(test_cmd, exp_dir, logs / "geotransformer_test.log", env)
    if not test_res["ok"]:
        result = {"status": "TEST_FAILED", "blockers": ["GEOTRANSFORMER_TEST_FAILED"], "commands_run": [test_res]}
        write_json(stage / "baseline_run_status.json", result)
        return result
    eval_res = run_logged(eval_cmd, exp_dir, logs / "geotransformer_eval_lgr.log", env)
    result = {
        "status": "BASELINE_RAN" if eval_res["ok"] else "EVAL_FAILED",
        "blockers": [] if eval_res["ok"] else ["GEOTRANSFORMER_EVAL_FAILED"],
        "commands_run": [test_res, eval_res],
    }
    write_json(stage / "baseline_run_status.json", result)
    return result


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    parser.add_argument("--geotransformer_root", default=layout["GEOTRANSFORMER_ROOT"])
    parser.add_argument("--threedmatch_root", default=layout["THREEDMATCH_ROOT"])
    parser.add_argument("--cuda_visible_devices", default=layout["CUDA_VISIBLE_DEVICES"])
    args = parser.parse_args()
    result = run_baseline(Path(args.output_root), Path(args.geotransformer_root), Path(args.threedmatch_root), args.cuda_visible_devices)
    print(json.dumps({"status": result["status"], "blockers": result["blockers"]}, indent=2))
    return 0 if result["status"] == "BASELINE_RAN" else 2


if __name__ == "__main__":
    raise SystemExit(main())

