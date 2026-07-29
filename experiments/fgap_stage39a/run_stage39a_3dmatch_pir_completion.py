from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def search_labels(root: Path, stage29: Path, stage28: Path, stage27: Path, stage6g: Path, data_root: Path) -> List[Dict[str, object]]:
    candidates = [
        stage29 / "overlap_labels",
        stage28 / "overlap_labels",
        stage27 / "overlap_labels",
        stage6g / "pir_labels",
        data_root / "overlap",
        data_root / "patches",
        data_root / "superpoints",
    ]
    rows = []
    for path in candidates:
        rows.append({"path": str(path), "exists": path.exists(), "exact_pir_label_candidate": path.exists(), "status": "NOT_VERIFIED_OFFICIAL" if path.exists() else "MISSING"})
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--stage28_dir", required=True)
    p.add_argument("--stage27_dir", required=True)
    p.add_argument("--stage6g_dir", required=True)
    p.add_argument("--threedmatch_manifest", required=True)
    p.add_argument("--threedmatch_data_root", required=True)
    p.add_argument("--resolve_exact_pir_labels", action="store_true")
    p.add_argument("--compute_pir_proxy_if_exact_missing", action="store_true")
    p.add_argument("--patch_3dmatch_table", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_proxy_labeling", action="store_true")
    p.add_argument("--strict_no_official_benchmark_claim", action="store_true")
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()
    root = Path(args.repo_root).resolve()
    out = (root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stage29 = root / args.stage29_dir
    label_rows = search_labels(root, stage29, root / args.stage28_dir, root / args.stage27_dir, root / args.stage6g_dir, Path(args.threedmatch_data_root))
    exact_available = False
    write_csv(out / "pir_label_search.csv", label_rows)
    pair_rows = read_csv(stage29 / "stage29e_variant_eval" / "variant_pair_metrics.csv")
    summary_rows = read_csv(stage29 / "stage29e_variant_eval" / "variant_summary_metrics.csv")
    proxy_pairs = []
    if args.compute_pir_proxy_if_exact_missing and not exact_available:
        for r in pair_rows:
            out_row = dict(r)
            out_row["exact_PIR"] = "NA"
            out_row["PIR_proxy"] = r.get("IR", "NA")
            out_row["PIR_proxy_definition"] = "retained_correspondence_inlier_ratio"
            proxy_pairs.append(out_row)
        proxy_summary = []
        for r in summary_rows:
            out_row = dict(r)
            out_row["exact_PIR"] = "NA"
            out_row["PIR_proxy"] = r.get("IR", "NA")
            out_row["PIR_proxy_definition"] = "mean retained candidate inlier ratio from Stage29 fresh retained-ID metric adapter"
            proxy_summary.append(out_row)
    else:
        proxy_summary = []
    write_text(
        out / "pir_proxy_definition.md",
        "# 3DMatch PIR Proxy Definition\n\n"
        "Exact official PIR/overlap labels were not found or verified. `PIR_proxy` is computed as the retained correspondence inlier ratio already used by the Stage29 fresh metric adapter: `num_inliers / num_matches` under the existing inlier threshold and GT transform metric-evaluation path. It is not official PIR because it is correspondence-level retained-set inlier ratio, not official patch/superpoint overlap labeling.\n",
    )
    write_csv(out / "pir_proxy_pair_metrics.csv", proxy_pairs)
    write_csv(out / "pir_proxy_summary.csv", proxy_summary)
    lines = [
        "| method | exact PIR | PIR_proxy | FMR | IR | RR | RRE | RTE | Cand.Red. | caveat |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in proxy_summary:
        lines.append(f"| {r.get('method')} | unavailable | {r.get('PIR_proxy')} | {r.get('FMR')} | {r.get('IR')} | {r.get('RR')} | {r.get('RRE')} | {r.get('RTE')} | {r.get('candidate_reduction')} | CPU-smoke; PIR_proxy is not official PIR |")
    write_text(out / "patched_3dmatch_table.md", "\n".join(lines) + "\n")
    dash = {
        "exact_pir_available": exact_available,
        "pir_proxy_computed": bool(proxy_summary),
        "pir_proxy_definition": "retained_correspondence_inlier_ratio",
        "methods": len(proxy_summary),
        "official_3dmatch_claim": False,
        "blockers": [] if proxy_summary else ["PIR_PROXY_NOT_COMPUTED"],
    }
    write_json(out / "stage39a_dashboard.json", dash)
    write_text(out / "stage39a_report.md", json.dumps(dash, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

