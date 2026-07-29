from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT_FOR_IMPORTS = Path(__file__).resolve().parents[2]
if str(REPO_ROOT_FOR_IMPORTS) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT_FOR_IMPORTS))

from experiments.fgap_stage37f.motchallenge_output_converter import convert_outputs
from experiments.fgap_stage37f.run_hota_controlled_eval import run_hota_if_ready
from experiments.fgap_stage37f.trackeval_install_or_import import install_or_clone, write_json, write_text


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--mot_root", required=True)
    p.add_argument("--stage37d_dir", required=True)
    p.add_argument("--stage37e_dir", required=True)
    p.add_argument("--stage33a_dir", required=True)
    p.add_argument("--stage38d_dir", required=True)
    p.add_argument("--try_trackeval_import", action="store_true")
    p.add_argument("--try_lightweight_trackeval_install_or_clone", action="store_true")
    p.add_argument("--convert_to_motchallenge_format", action="store_true")
    p.add_argument("--run_controlled_hota_if_ready", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_no_system_install", action="store_true")
    p.add_argument("--strict_no_official_benchmark_claim", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    root = Path(args.repo_root).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tool = install_or_clone(root, out, args.try_lightweight_trackeval_install_or_clone)
    converted = convert_outputs(root, out, root / args.stage38d_dir) if args.convert_to_motchallenge_format else {"converted": False}
    hota = run_hota_if_ready(out, tool, converted) if args.run_controlled_hota_if_ready else {"computed": False, "blocker": "NOT_REQUESTED"}
    status = "MOT_CONTROLLED_METRIC_ALIGNED_EXTENDED" if hota.get("computed") else "MOT_CONTROLLED_METRIC_ALIGNED_CORE_PLUS_MTML"
    dash = {
        "trackeval_ready": bool(tool.get("ready")),
        "trackeval_path": tool.get("path", ""),
        "motchallenge_format_converted": bool(converted.get("converted")),
        "hota_computed": bool(hota.get("computed")),
        "hota_metrics": hota.get("metrics", []),
        "blocker": hota.get("blocker", tool.get("blocker", "")),
        "mot_metric_status": status,
        "official_motchallenge_claim": False,
    }
    write_json(out / "stage37f_dashboard.json", dash)
    write_text(out / "stage37f_report.md", json.dumps(dash, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
