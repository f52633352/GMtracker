from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping


FLOAT_RE = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"

EVAL_PATTERNS = {
    "coarse": re.compile(rf"Coarse\s+Matching\s*,\s*PIR\s*:\s*{FLOAT_RE}", re.IGNORECASE),
    "fine": re.compile(
        rf"Fine\s+Matching\s*,\s*FMR\s*:\s*{FLOAT_RE}\s*,\s*IR\s*:\s*{FLOAT_RE}",
        re.IGNORECASE,
    ),
    "registration": re.compile(
        rf"Registration\s*,\s*RR\s*:\s*{FLOAT_RE}\s*,\s*mean_RRE\s*:\s*{FLOAT_RE}"
        rf"\s*,\s*mean_RTE\s*:\s*{FLOAT_RE}\s*,\s*median_RRE\s*:\s*{FLOAT_RE}"
        rf"\s*,\s*median_RTE\s*:\s*{FLOAT_RE}",
        re.IGNORECASE,
    ),
}

TEST_SUMMARY_PATTERN = re.compile(
    rf"\bPIR\s*:\s*{FLOAT_RE}.*?\bIR\s*:\s*{FLOAT_RE}.*?\bRRE\s*:\s*{FLOAT_RE}"
    rf".*?\bRTE\s*:\s*{FLOAT_RE}.*?\bRMSE\s*:\s*{FLOAT_RE}.*?\bRR\s*:\s*{FLOAT_RE}",
    re.IGNORECASE,
)

KV_PATTERN = re.compile(rf"\b([A-Za-z_][A-Za-z0-9_]*)\s*:\s*{FLOAT_RE}")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_lines(path: Path) -> List[str]:
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def _metric_rows(metrics: Mapping[str, float], source_kind: str, source_file: Path) -> List[Dict[str, object]]:
    return [
        {
            "source_kind": source_kind,
            "source_file": str(source_file),
            "metric": key,
            "value": value,
        }
        for key, value in metrics.items()
    ]


def parse_eval_lgr_aggregate(log_path: Path) -> Dict[str, object]:
    """Parse only final eval.py --method=lgr aggregate signatures.

    This intentionally ignores generic metric mentions and test.py pair-level lines.
    The last occurrence of each aggregate signature is used to prefer final CRIT output.
    """

    if not log_path.exists():
        return {
            "status": "MISSING_EVAL_LGR_LOG",
            "source_file": str(log_path),
            "metrics": {},
            "matched_lines": {},
            "missing_metrics": [
                "PIR",
                "FMR",
                "IR",
                "RR",
                "mean_RRE",
                "mean_RTE",
                "median_RRE",
                "median_RTE",
            ],
        }

    metrics: MutableMapping[str, float] = {}
    matched_lines: MutableMapping[str, str] = {}
    for line in _read_lines(log_path):
        coarse = EVAL_PATTERNS["coarse"].search(line)
        if coarse:
            metrics["PIR"] = float(coarse.group(1))
            matched_lines["Coarse Matching"] = line.strip()
            continue
        fine = EVAL_PATTERNS["fine"].search(line)
        if fine:
            metrics["FMR"] = float(fine.group(1))
            metrics["IR"] = float(fine.group(2))
            matched_lines["Fine Matching"] = line.strip()
            continue
        registration = EVAL_PATTERNS["registration"].search(line)
        if registration:
            metrics["RR"] = float(registration.group(1))
            metrics["mean_RRE"] = float(registration.group(2))
            metrics["mean_RTE"] = float(registration.group(3))
            metrics["median_RRE"] = float(registration.group(4))
            metrics["median_RTE"] = float(registration.group(5))
            matched_lines["Registration"] = line.strip()

    required = ["PIR", "FMR", "IR", "RR", "mean_RRE", "mean_RTE", "median_RRE", "median_RTE"]
    missing = [key for key in required if key not in metrics]
    return {
        "status": "EVAL_LGR_AGGREGATE_PARSED" if not missing else "EVAL_LGR_AGGREGATE_INCOMPLETE",
        "source_kind": "eval_lgr_official_aggregate",
        "source_file": str(log_path),
        "metrics": dict(metrics),
        "matched_lines": dict(matched_lines),
        "missing_metrics": missing,
        "parser_guardrails": [
            "parsed only Coarse Matching aggregate line",
            "parsed only Fine Matching aggregate line",
            "parsed only Registration aggregate line",
            "did not parse geotransformer_test.log pair-level metrics as official aggregate",
        ],
    }


def parse_test_py_summary(log_path: Path) -> Dict[str, object]:
    """Parse the final test.py CRIT summary as a non-official generation summary."""

    if not log_path.exists():
        return {
            "status": "MISSING_TEST_PY_LOG",
            "source_kind": "test_py_pair_generation_summary",
            "source_file": str(log_path),
            "metrics": {},
            "matched_line": None,
        }

    selected_line = None
    for line in _read_lines(log_path):
        if "CRIT" not in line.upper():
            continue
        if TEST_SUMMARY_PATTERN.search(line):
            selected_line = line.strip()

    if selected_line is None:
        return {
            "status": "TEST_PY_FINAL_CRIT_SUMMARY_NOT_FOUND",
            "source_kind": "test_py_pair_generation_summary",
            "source_file": str(log_path),
            "metrics": {},
            "matched_line": None,
        }

    metrics: Dict[str, float] = {}
    for key, value in KV_PATTERN.findall(selected_line):
        metrics[key] = float(value)
    return {
        "status": "TEST_PY_FINAL_CRIT_SUMMARY_PARSED",
        "source_kind": "test_py_pair_generation_summary",
        "source_file": str(log_path),
        "metrics": metrics,
        "matched_line": selected_line,
        "parser_guardrails": [
            "requires CRIT line",
            "kept separate from eval_lgr_official_aggregate",
            "not used as final official metrics",
        ],
    }


def write_metric_outputs(output_dir: Path, aggregate: Mapping[str, object], test_summary: Mapping[str, object]) -> None:
    aggregate_metrics = aggregate.get("metrics", {})
    test_metrics = test_summary.get("metrics", {})

    write_json(output_dir / "fixed_official_geotransformer_metrics.json", aggregate)
    write_csv(
        output_dir / "fixed_official_geotransformer_metrics.csv",
        _metric_rows(aggregate_metrics, "eval_lgr_official_aggregate", Path(str(aggregate.get("source_file", "")))),
    )
    write_json(output_dir / "test_py_summary_metrics.json", test_summary)
    write_csv(
        output_dir / "test_py_summary_metrics.csv",
        _metric_rows(test_metrics, "test_py_pair_generation_summary", Path(str(test_summary.get("source_file", "")))),
    )

    lines = [
        "# Stage42B Fixed Metric Parser Report",
        "",
        "## Official eval_lgr aggregate",
        "",
        f"- status: `{aggregate.get('status')}`",
        f"- source: `{aggregate.get('source_file')}`",
        f"- missing metrics: `{aggregate.get('missing_metrics', [])}`",
        "",
    ]
    for key, value in aggregate_metrics.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Preserved test.py summary",
            "",
            f"- status: `{test_summary.get('status')}`",
            f"- source kind: `{test_summary.get('source_kind')}`",
            f"- source: `{test_summary.get('source_file')}`",
            "",
        ]
    )
    for key, value in test_metrics.items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(
        [
            "",
            "## Guardrails",
            "",
            "- Pair-level `test.py` lines are not accepted as official aggregate metrics.",
            "- `test.py` final CRIT summary is preserved separately as pair generation summary.",
            "- Missing aggregate lines are reported as blockers instead of backfilled.",
        ]
    )
    ensure_dir(output_dir)
    (output_dir / "fixed_metric_parser_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

