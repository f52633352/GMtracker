from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch

from geotransformer_metric_adapter import compute_pair_metrics, summarize_metrics
from geotransformer_smoke_runner import run_forward_smoke


def load_packed_items(packed_data_dir: Path, max_pairs: int) -> List[Dict[str, object]]:
    item_dir = packed_data_dir / "packed_items"
    paths = sorted(item_dir.glob("*.pth"))[:max_pairs]
    items: List[Dict[str, object]] = []
    for path in paths:
        item = torch.load(path, map_location="cpu")
        item["packed_path"] = str(path)
        items.append(item)
    return items


def run_forward_and_metrics(
    geotransformer_root: Path,
    checkpoint_path: Path,
    packed_data_dir: Path,
    max_pairs: int,
) -> Dict[str, object]:
    items = load_packed_items(packed_data_dir, max_pairs)
    rows, outputs, model_info = run_forward_smoke(geotransformer_root, checkpoint_path, items, max_pairs)
    metric_rows = []
    for output in outputs:
        if output.get("estimated_transform") is not None:
            metric_rows.append(compute_pair_metrics(output))
    return {
        "items_loaded": len(items),
        "forward_rows": rows,
        "outputs": outputs,
        "model_info": model_info,
        "metric_rows": metric_rows,
        "metric_summary": summarize_metrics(metric_rows),
    }
