from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List

from experiments.fgap_stage42_server_handoff.server_env_audit import default_layout


METRICS = ["PIR", "FMR", "IR", "RR", "RRE", "RTE"]


def parse_metric_text(text: str) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    for name in METRICS:
        patterns = [
            rf"\b{name}\b\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
            rf"\b{name.lower()}\b\s*[:=]\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)",
        ]
        for pat in patterns:
            match = re.search(pat, text)
            if match:
                metrics[name] = float(match.group(1))
                break
    return metrics


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"])
        writer.writeheader()
        writer.writerows(rows)


def collect_metrics(output_root: Path) -> Dict[str, object]:
    logs = list(output_root.rglob("*.log")) + list(output_root.rglob("*.txt"))
    parsed: Dict[str, float] = {}
    sources: List[str] = []
    for path in logs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        found = parse_metric_text(text)
        if found:
            parsed.update(found)
            sources.append(str(path))
    status = "METRICS_PARSED" if parsed else "METRICS_NOT_FOUND_IN_LOGS"
    result = {"status": status, "metrics": parsed, "sources": sources}
    stage = output_root / "metric_collection"
    write_json(stage / "geotransformer_metric_collection.json", result)
    write_csv(stage / "geotransformer_metric_collection.csv", [{"metric": k, "value": v} for k, v in parsed.items()])
    (stage / "geotransformer_metric_collection.md").write_text(
        "# GeoTransformer Metric Collection\n\n"
        + f"- status: `{status}`\n"
        + "\n".join(f"- {k}: `{v}`" for k, v in parsed.items())
        + ("\n" if parsed else "- No official metrics parsed. Inspect raw logs.\n"),
        encoding="utf-8",
    )
    return result


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    args = parser.parse_args()
    result = collect_metrics(Path(args.output_root))
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "METRICS_PARSED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

