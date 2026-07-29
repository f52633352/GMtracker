from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage27.fresh_3dmatch_metric_recompute import compute_metrics_from_npz, summarize
from experiments.fgap_stage27.geotransformer_cpu_forward_serializer import write_csv


def write_fresh_metric_outputs(pair_rows: List[Dict[str, object]], summary_rows: List[Dict[str, object]], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "fresh_pair_metrics.csv", pair_rows)
    write_csv(output_dir / "fresh_summary_metrics.csv", summary_rows)
    report = [
        "# Stage 28 Fresh Metric Recompute",
        "",
        "- Metrics are freshly recomputed from actual retained correspondence IDs.",
        "- GT transforms are used only by the metric adapter.",
        "- Exact PIR is unavailable; PIR_proxy is not used.",
    ]
    (output_dir / "fresh_metric_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"fresh_metric_recompute_available": bool(pair_rows), "summary_rows": summary_rows}


def baseline_validation(raw_dir: Path) -> Dict[str, object]:
    rows = [compute_metrics_from_npz(path, None, use_model_transform=True) for path in sorted(raw_dir.glob("*.npz"))]
    return summarize(rows, "GeoTransformer CPU-smoke baseline")

