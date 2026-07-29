from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage42_server_handoff.server_env_audit import default_layout


SUPPORTED_HINTS = ["corr", "correspond", "match", "score", "registration"]


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def find_candidate_outputs(output_root: Path) -> List[str]:
    hits: List[str] = []
    for pattern in ["*.npz", "*.pth", "*.pt", "*.pkl", "*.json", "*.jsonl"]:
        for path in output_root.rglob(pattern):
            low = path.name.lower()
            if any(h in low for h in SUPPORTED_HINTS):
                hits.append(str(path))
    return hits[:200]


def run_fapmatcher_probe(output_root: Path) -> Dict[str, object]:
    hits = find_candidate_outputs(output_root)
    stage = output_root / "fapmatcher_official_outputs"
    if not hits:
        result = {
            "status": "BLOCKED_OFFICIAL_CORRESPONDENCE_OUTPUTS_NOT_FOUND",
            "blockers": ["No official GeoTransformer correspondence/candidate output files were found."],
            "candidate_output_files": [],
            "metrics": {},
        }
    else:
        result = {
            "status": "BLOCKED_OFFICIAL_OUTPUT_ADAPTER_REQUIRED",
            "blockers": [
                "Official output files exist, but this handoff does not fabricate a retained-set adapter.",
                "Implement/verify exact raw correspondence key mapping before computing FAPMatcher official metrics.",
            ],
            "candidate_output_files": hits,
            "metrics": {},
        }
    write_json(stage / "fapmatcher_official_output_probe.json", result)
    (stage / "fapmatcher_official_output_probe.md").write_text(
        "# FAPMatcher Official Output Probe\n\n"
        + f"- status: `{result['status']}`\n"
        + "\n".join(f"- blocker: `{b}`" for b in result["blockers"])
        + "\n\n## Candidate files\n"
        + "\n".join(f"- `{p}`" for p in hits[:50])
        + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    args = parser.parse_args()
    result = run_fapmatcher_probe(Path(args.output_root))
    print(json.dumps({"status": result["status"], "blockers": result["blockers"]}, indent=2))
    return 0 if result["status"] == "FAPMATCHER_METRICS_COMPUTED" else 2


if __name__ == "__main__":
    raise SystemExit(main())

