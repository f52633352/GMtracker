from __future__ import annotations

import csv
import json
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


def read_stage28_pair_ids(stage28_dir: Path) -> List[str]:
    path = stage28_dir / "stage28a_pair_selection" / "selected_20_pairs.csv"
    ids: List[str] = []
    if not path.exists():
        return ids
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pair_id = row.get("pair_id")
            if pair_id:
                ids.append(pair_id)
    return ids


def select_all_pairs(manifest: Path, stage28_dir: Path, max_pairs: int, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = read_jsonl(manifest)
    by_id = {str(row.get("pair_id", "")): row for row in manifest_rows}
    selected: List[Dict[str, object]] = []
    selected_ids = set()
    stage28_ids = read_stage28_pair_ids(stage28_dir)

    for pair_id in stage28_ids:
        if pair_id in by_id and pair_id not in selected_ids and len(selected) < max_pairs:
            selected.append(by_id[pair_id])
            selected_ids.add(pair_id)

    for row in manifest_rows:
        if len(selected) >= max_pairs:
            break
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
                "from_stage28_seed": row.get("pair_id", "") in set(stage28_ids),
            }
        )
    write_csv(output_dir / "selected_all_pairs.csv", out_rows)
    report = [
        "# Stage 29 All-Pair Selection",
        "",
        f"- Manifest rows available: `{len(manifest_rows)}`",
        f"- Max requested pairs: `{max_pairs}`",
        f"- Selected pairs: `{len(selected)}`",
        f"- Stage 28 seed pairs included first: `{sum(1 for row in out_rows if row['from_stage28_seed'])}`",
        "- Selection is deterministic manifest order after Stage 28 seed pairs.",
        "- No metrics or GT quality are used for selection.",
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

