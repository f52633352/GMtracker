from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stage27_pair_ids(stage27_dir: Path) -> List[str]:
    raw_dir = stage27_dir / "stage27a_raw_forward" / "raw_correspondences"
    ids = []
    for path in sorted(raw_dir.glob("*.npz")):
        ids.append(path.stem)
    if ids:
        return ids
    summary = stage27_dir / "stage27a_raw_forward" / "raw_forward_summary.csv"
    if summary.exists():
        with summary.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                pair_id = row.get("pair_id")
                if pair_id:
                    ids.append(pair_id)
    return ids


def select_20_pairs(manifest: Path, stage27_dir: Path, max_pairs: int, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(manifest)
    by_id = {str(row.get("pair_id", "")): row for row in rows}
    selected: List[Dict[str, object]] = []
    selected_ids = set()

    for pair_id in stage27_pair_ids(stage27_dir):
        if pair_id in by_id and pair_id not in selected_ids:
            selected.append(by_id[pair_id])
            selected_ids.add(pair_id)

    by_scene: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for row in rows:
        pair_id = str(row.get("pair_id", ""))
        if pair_id in selected_ids:
            continue
        by_scene[str(row.get("scene_id", ""))].append(row)

    scene_names = sorted(by_scene)
    while len(selected) < max_pairs and any(by_scene.values()):
        for scene in scene_names:
            if len(selected) >= max_pairs:
                break
            if not by_scene[scene]:
                continue
            row = by_scene[scene].pop(0)
            pair_id = str(row.get("pair_id", ""))
            if pair_id not in selected_ids:
                selected.append(row)
                selected_ids.add(pair_id)

    out_rows = []
    for index, row in enumerate(selected):
        out_rows.append(
            {
                "selection_index": index,
                "pair_id": row.get("pair_id", ""),
                "scene_id": row.get("scene_id", ""),
                "source_fragment": row.get("source_fragment", ""),
                "target_fragment": row.get("target_fragment", ""),
                "from_stage27_seed": row.get("pair_id", "") in set(stage27_pair_ids(stage27_dir)),
            }
        )
    write_csv(output_dir / "selected_20_pairs.csv", out_rows)
    report = [
        "# Stage 28 Pair Selection",
        "",
        f"- Manifest rows available: `{len(rows)}`",
        f"- Requested pairs: `{max_pairs}`",
        f"- Selected pairs: `{len(selected)}`",
        "- Selection is deterministic and does not use metrics or GT quality.",
        "- Stage 27 pairs are included first; additional pairs are round-robin by scene where scene metadata is present.",
    ]
    (output_dir / "pair_selection_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return {"selected": selected, "selected_count": len(selected), "rows": out_rows}


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or ["status"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

