from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.fgap_stage42_server_handoff.collect_geotransformer_metrics import collect_metrics
from experiments.fgap_stage42_server_handoff.export_stage42_server_results import export_results
from experiments.fgap_stage42_server_handoff.run_fapmatcher_on_official_outputs_if_available import run_fapmatcher_probe
from experiments.fgap_stage42_server_handoff.run_geotransformer_official_3dmatch_baseline import run_baseline
from experiments.fgap_stage42_server_handoff.server_asset_audit import audit_assets
from experiments.fgap_stage42_server_handoff.server_env_audit import audit_environment, default_layout


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    parser.add_argument("--geotransformer_root", default=layout["GEOTRANSFORMER_ROOT"])
    parser.add_argument("--threedmatch_root", default=layout["THREEDMATCH_ROOT"])
    parser.add_argument("--cuda_visible_devices", default=layout["CUDA_VISIBLE_DEVICES"])
    parser.add_argument("--audit_env", action="store_true")
    parser.add_argument("--audit_assets", action="store_true")
    parser.add_argument("--run_baseline", action="store_true")
    parser.add_argument("--collect_metrics", action="store_true")
    parser.add_argument("--run_fapmatcher_probe", action="store_true")
    parser.add_argument("--export_results", action="store_true")
    args = parser.parse_args()
    output_root = Path(args.output_root)
    geotransformer_root = Path(args.geotransformer_root)
    threedmatch_root = Path(args.threedmatch_root)
    summary = {}
    if args.audit_env:
        summary["env"] = audit_environment(output_root, geotransformer_root)
    if args.audit_assets:
        summary["assets"] = audit_assets(output_root, geotransformer_root, threedmatch_root)
    if args.run_baseline:
        summary["baseline"] = run_baseline(output_root, geotransformer_root, threedmatch_root, args.cuda_visible_devices)
    if args.collect_metrics:
        summary["metrics"] = collect_metrics(output_root)
    if args.run_fapmatcher_probe:
        summary["fapmatcher"] = run_fapmatcher_probe(output_root)
    if args.export_results:
        summary["export"] = export_results(output_root, output_root / "stage42b_server_results_for_windows.zip")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "stage42_server_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(output_root / "stage42_server_summary.json"), "steps": list(summary)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

