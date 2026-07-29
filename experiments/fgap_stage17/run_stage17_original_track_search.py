from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


PROTECTED_FILES = [
    "GMMOT/gmatching.py",
    "GMMOT/assignment.py",
    "utils/tracker.py",
    "gmtracker_app.py",
]

SCAN_TERMS = [
    "GMatcher",
    "gmatcher",
    "graph matching",
    "ScanNet",
    "scannet",
    "SuperGlue",
    "LoFTR",
    "QuadTree",
    "quadtree",
    "image matching",
    "pose_auc",
    "AUC@5",
    "AUC@10",
    "AUC@20",
    "matching score",
    "match precision",
    "checkpoint",
    "pretrained",
    "indoor",
    "eval",
    "evaluate",
]

THREED_TERMS = [
    "3DMatch",
    "3dmatch",
    "GeoTransformer",
    "geotransformer",
    "registration",
    "point cloud",
    "graph matching",
    "PIR",
    "FMR",
    "IR",
    "RR",
    "RRE",
    "RTE",
    "overlap",
    "superpoint",
    "patch",
    "checkpoint",
    "pretrained",
    "eval",
    "benchmark",
]

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".rst",
    ".yml",
    ".yaml",
    ".json",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".sh",
    ".ps1",
    ".bat",
    ".tex",
    ".bib",
    ".csv",
}

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ipynb_checkpoints",
    "node_modules",
    "venv",
    ".venv",
    "env",
    ".env",
}

MAX_TEXT_BYTES = 1_250_000
MAX_HITS_PER_FILE = 8


@dataclass
class RepoAudit:
    name: str
    path: str
    exists: bool
    remote: str
    commit: str
    likely_role: str
    configs_found: str
    checkpoints_found: str
    eval_scripts_found: str
    matching_metrics_found: str
    runnable_on_current_mini_data: str
    notes: str


def norm_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def command_output(args: Sequence[str], cwd: Path) -> str:
    try:
        proc = subprocess.run(args, cwd=str(cwd), text=True, capture_output=True, timeout=20)
        if proc.returncode != 0:
            return ""
        return proc.stdout.strip()
    except Exception:
        return ""


def protected_diff_status(repo_root: Path) -> str:
    diff = command_output(["git", "diff", "--", *PROTECTED_FILES], repo_root)
    return "CLEAN" if not diff.strip() else "MODIFIED"


def iter_files(roots: Iterable[Path]) -> Iterable[Path]:
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d not in SKIP_DIRS and not d.startswith(".git")
            ]
            for filename in filenames:
                path = Path(dirpath) / filename
                key = str(path.resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                yield path


def is_text_candidate(path: Path) -> bool:
    if path.suffix.lower() in TEXT_EXTENSIONS:
        return True
    lowered = path.name.lower()
    return lowered.startswith("readme") or lowered in {"license", "makefile"}


def read_text_prefix(path: Path) -> str:
    try:
        data = path.read_bytes()[:MAX_TEXT_BYTES]
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def asset_type(path: Path, line: str) -> str:
    lower = f"{path.name} {line}".lower()
    if any(tok in lower for tok in ["checkpoint", "ckpt", "pretrained", "weights", ".pth", ".pt"]):
        return "checkpoint_or_weight_reference"
    if any(tok in lower for tok in ["auc", "pose_auc", "precision", "matching score", "pir", "fmr", "rre", "rte"]):
        return "metric_or_eval_reference"
    if path.suffix.lower() in {".yaml", ".yml", ".json", ".cfg", ".ini"}:
        return "config"
    if path.suffix.lower() == ".py":
        return "code"
    if path.suffix.lower() in {".md", ".txt", ".rst", ".tex", ".bib"}:
        return "doc"
    return "other"


def classify_hit(path: Path, line: str, dataset: str) -> str:
    p = norm_path(path).lower()
    text = line.lower()
    if dataset == "ScanNet":
        if "gmatcher" in p or "gmatcher" in text:
            return "ORIGINAL_TRACK_CANDIDATE"
        if "quadtree" in p or "quadtree" in text:
            return "SUPPORTING_BASELINE"
        if "loftr" in p or "loftr" in text or "superglue" in p or "superglue" in text:
            return "EXTERNAL_SUBSTITUTE"
        if "pose_auc" in text or "auc@5" in text or "matching score" in text:
            return "METRIC_UTILITY_ONLY"
    else:
        if "geotransformer" in p or "geotransformer" in text:
            return "EXTERNAL_SUBSTITUTE"
        if "3dmatch" in p and any(tok in text for tok in ["pir", "fmr", "rr", "rre", "rte", "benchmark"]):
            return "ORIGINAL_TRACK_CANDIDATE"
        if any(tok in text for tok in ["pir", "fmr", "rr", "rre", "rte"]):
            return "METRIC_UTILITY_ONLY"
    return "NOT_RELEVANT"


def search_local(roots: Sequence[Path]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    all_terms = {"ScanNet": SCAN_TERMS, "3DMatch": THREED_TERMS}
    for path in iter_files(roots):
        path_lower = norm_path(path).lower()
        path_hits: List[tuple[str, str, int, str]] = []
        for dataset, terms in all_terms.items():
            for term in terms:
                if term.lower() in path_lower:
                    path_hits.append((dataset, term, 0, path.name))
                    break
        if is_text_candidate(path):
            text = read_text_prefix(path)
            if text:
                lines = text.splitlines()
                for dataset, terms in all_terms.items():
                    count = 0
                    for idx, line in enumerate(lines, 1):
                        low = line.lower()
                        matched = next((term for term in terms if term.lower() in low), None)
                        if matched:
                            path_hits.append((dataset, matched, idx, line.strip()[:320]))
                            count += 1
                            if count >= MAX_HITS_PER_FILE:
                                break
        for dataset, term, line_no, snippet in path_hits[: MAX_HITS_PER_FILE * 2]:
            rows.append({
                "dataset": dataset,
                "file_path": norm_path(path),
                "repo_name": infer_repo_name(path),
                "term": term,
                "line": line_no,
                "snippet": snippet,
                "asset_type": asset_type(path, snippet),
                "classification": classify_hit(path, snippet, dataset),
                "runnable": infer_runnable(path, snippet),
                "missing_dependencies_assets": infer_missing(path, snippet),
            })
    return rows


def infer_repo_name(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    known = ["supergluepretrainednetwork", "loftr", "quadtreeattention", "geotransformer", "fcgf", "gmtracker"]
    for part in path.parts:
        if part.lower() in known:
            return part
    if "external" in parts:
        idx = parts.index("external")
        if idx + 1 < len(path.parts):
            return path.parts[idx + 1]
    return "GMTracker"


def infer_runnable(path: Path, snippet: str) -> str:
    low = f"{path.name} {snippet}".lower()
    if "missing" in low or "todo" in low:
        return "unknown_or_blocked"
    if path.suffix.lower() == ".py" and any(tok in low for tok in ["eval", "test", "demo", "match"]):
        return "maybe"
    if any(tok in low for tok in ["download", "checkpoint", "ckpt", "dataset"]):
        return "requires_assets"
    return "unknown"


def infer_missing(path: Path, snippet: str) -> str:
    low = f"{path} {snippet}".lower()
    missing = []
    if "checkpoint" in low or "ckpt" in low or "pretrained" in low:
        missing.append("checkpoint")
    if "dataset" in low or "scannet" in low or "3dmatch" in low:
        missing.append("dataset_or_pair_data")
    if "cuda" in low:
        missing.append("cuda_extension_or_gpu_runtime")
    return ";".join(sorted(set(missing)))


def trace_references(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    url_re = re.compile(r"https?://[^\s)'\"<>]+")
    traced: List[Dict[str, object]] = []
    for row in rows:
        path = Path(str(row["file_path"]))
        if path.suffix.lower() not in {".md", ".txt", ".rst", ".tex", ".bib", ".yaml", ".yml", ".json", ".py"}:
            continue
        text = read_text_prefix(path)
        if not text:
            continue
        for idx, line in enumerate(text.splitlines(), 1):
            urls = url_re.findall(line)
            interesting = any(tok in line.lower() for tok in [
                "github", "checkpoint", "pretrained", "download", "paper", "arxiv",
                "scannet", "3dmatch", "geotransformer", "gmatcher", "quadtree", "loftr",
            ])
            if not urls and not interesting:
                continue
            dataset = "ScanNet" if any(tok in line.lower() for tok in ["scannet", "loftr", "superglue", "quadtree", "gmatcher"]) else "3DMatch" if any(tok in line.lower() for tok in ["3dmatch", "geotransformer", "fcgf"]) else "unknown"
            cls = classify_hit(path, line, dataset if dataset != "unknown" else "ScanNet")
            traced.append({
                "dataset": dataset,
                "file_path": norm_path(path),
                "line": idx,
                "snippet": line.strip()[:360],
                "urls": " ".join(urls),
                "classification": cls,
            })
            if len(traced) > 2500:
                return traced
    return traced


def list_candidate_repos(external_root: Path) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    names = {
        "SuperGluePretrainedNetwork",
        "LoFTR",
        "QuadTreeAttention",
        "GeoTransformer",
        "FCGF",
    }
    if not external_root.exists():
        return found
    for path in external_root.rglob("*"):
        if path.is_dir() and path.name in names:
            found[path.name] = path
    return found


def find_files(root: Path, patterns: Sequence[str]) -> List[str]:
    if not root.exists():
        return []
    out = []
    lowered = [p.lower() for p in patterns]
    for path in iter_files([root]):
        low = norm_path(path).lower()
        if any(pat in low for pat in lowered):
            out.append(norm_path(path))
        if len(out) >= 60:
            break
    return out


def git_remote(path: Path) -> str:
    return command_output(["git", "-C", str(path), "remote", "get-url", "origin"], path.parent)


def git_commit(path: Path) -> str:
    return command_output(["git", "-C", str(path), "rev-parse", "HEAD"], path.parent)


def audit_repos(external_root: Path) -> List[RepoAudit]:
    repos = list_candidate_repos(external_root)
    rows: List[RepoAudit] = []
    for name in ["SuperGluePretrainedNetwork", "LoFTR", "QuadTreeAttention", "GeoTransformer", "FCGF"]:
        path = repos.get(name, external_root / name)
        exists = path.exists()
        configs = find_files(path, ["config", ".yaml", ".yml"]) if exists else []
        checkpoints = find_files(path, [".ckpt", ".pth", ".pt", "pretrained", "weight"]) if exists else []
        evals = find_files(path, ["eval", "test", "benchmark", "demo", "match_pairs"]) if exists else []
        metrics = find_files(path, ["pose_auc", "auc", "fmr", "pir", "rre", "rte", "matching_score"]) if exists else []
        if name == "QuadTreeAttention":
            role = "SUPPORTING_BASELINE_OR_POSSIBLE_SCANNET_TRACK_COMPONENT"
        elif name in {"SuperGluePretrainedNetwork", "LoFTR"}:
            role = "EXTERNAL_SCANNET_BASELINE"
        elif name == "GeoTransformer":
            role = "EXTERNAL_3DMATCH_BASELINE"
        elif name == "FCGF":
            role = "SUPPORTING_3DMATCH_FEATURE_BASELINE"
        else:
            role = "UNKNOWN"
        runnable = "maybe_with_assets" if exists and evals else "no"
        notes = []
        if exists and not checkpoints:
            notes.append("no local checkpoint found inside repo")
        if name == "QuadTreeAttention":
            notes.append("previous Stage 15D blocked by score_computation_cuda extension")
        if name == "GeoTransformer":
            notes.append("previous Stage 13B/14 indicated checkpoint/data/eval readiness incomplete")
        rows.append(RepoAudit(
            name=name,
            path=norm_path(path),
            exists=exists,
            remote=git_remote(path) if exists else "",
            commit=git_commit(path) if exists else "",
            likely_role=role,
            configs_found="\n".join(configs[:20]),
            checkpoints_found="\n".join(checkpoints[:20]),
            eval_scripts_found="\n".join(evals[:20]),
            matching_metrics_found="\n".join(metrics[:20]),
            runnable_on_current_mini_data=runnable,
            notes="; ".join(notes),
        ))
    return rows


def definition_doc() -> str:
    return """# Stage 17A: Original Track Definition

This audit uses a strict definition of an original experimental track.

An original track is not merely a strong external baseline. It requires the
experiment route used by the reference paper: code path, backbone/model,
checkpoint/config, input data format, and metric computation used for the
reported table.

## ScanNet Target

The ScanNet original track would include:

- the GMatcher / graph-matching image-matching pipeline if this is the target
  paper's reported ScanNet route;
- QuadTree / LoFTR / SuperGlue components only if the reference paper explicitly
  used that pipeline as its reported ScanNet experiment;
- ScanNet pair-list/data preparation compatible with the reported protocol;
- AUC@5, AUC@10, AUC@20, precision, and matching-score evaluation;
- the pretrained checkpoint and config used for the reported table, or an
  official documented checkpoint link;
- a minimal smoke path that can execute the same experiment logic on a reduced
  local subset.

## 3DMatch Target

The 3DMatch original track would include:

- the original GeoTransformer or graph-matching-enhanced registration pipeline
  used by the reference paper;
- 3DMatch descriptors, superpoints, patches, or overlap labels in the expected
  data format;
- PIR, FMR, IR, RR, RRE, and RTE evaluation if these are reported;
- exact PIR labels if exact PIR is claimed;
- the pretrained checkpoint and config used for the reported table, or an
  official documented checkpoint link;
- a minimal smoke path that can execute the same experiment logic on a reduced
  local subset.

## Non-Original Examples

- SuperGlue, LoFTR, or GeoTransformer by themselves are external baselines unless
  documentation ties them directly to the target paper's reported experiment.
- FAPMatcher-SG and FAPMatcher-LoFTR are integration experiments, not original
  GMatcher reproduction tracks.
- Mini/proxy metrics are useful diagnostics but are not official benchmark
  reproduction.
"""


def markdown_hits(title: str, rows: Sequence[Dict[str, object]], dataset: str) -> str:
    selected = [r for r in rows if r.get("dataset") == dataset and r.get("classification") != "NOT_RELEVANT"]
    lines = [f"# {title}", "", f"Total relevant-ish hits: {len(selected)}", ""]
    grouped: Dict[str, List[Dict[str, object]]] = {}
    for row in selected:
        grouped.setdefault(str(row["classification"]), []).append(row)
    for cls, cls_rows in grouped.items():
        lines.extend([f"## {cls}", ""])
        for row in cls_rows[:80]:
            lines.append(f"- `{row['file_path']}:{row['line']}` [{row.get('asset_type', 'reference')}] {row['snippet']}")
        lines.append("")
    if not selected:
        lines.append("No local candidate reached the strict original-track evidence threshold.")
    return "\n".join(lines) + "\n"


def repo_audit_markdown(rows: Sequence[RepoAudit]) -> str:
    lines = ["# Stage 17D: Cloned Repository Audit", ""]
    for row in rows:
        lines.extend([
            f"## {row.name}",
            f"- Path: `{row.path}`",
            f"- Exists: `{row.exists}`",
            f"- Remote: `{row.remote}`",
            f"- Commit: `{row.commit}`",
            f"- Likely role: `{row.likely_role}`",
            f"- Runnable on current mini data: `{row.runnable_on_current_mini_data}`",
            f"- Notes: {row.notes or 'none'}",
            "",
        ])
    return "\n".join(lines)


def classify_feasibility(rows: Sequence[Dict[str, object]], repo_rows: Sequence[RepoAudit]) -> tuple[List[Dict[str, object]], Dict[str, object]]:
    def is_generated_fapmatcher_path(row: Dict[str, object]) -> bool:
        path = str(row.get("file_path", "")).replace("\\", "/").lower()
        generated_markers = [
            "/experiments/fgap_",
            "/outputs/fgap_",
            "/overleaf_fapmatcher",
        ]
        return any(marker in path for marker in generated_markers)

    scannet_original_hits = [
        r for r in rows
        if r.get("dataset") == "ScanNet"
        and r.get("classification") == "ORIGINAL_TRACK_CANDIDATE"
        and not is_generated_fapmatcher_path(r)
    ]
    threed_original_hits = [
        r for r in rows
        if r.get("dataset") == "3DMatch"
        and r.get("classification") == "ORIGINAL_TRACK_CANDIDATE"
        and not is_generated_fapmatcher_path(r)
    ]

    scannet_has_gmatcher_code = any("gmatcher" in str(r.get("file_path", "")).lower() or "gmatcher" in str(r.get("snippet", "")).lower() for r in scannet_original_hits)
    scannet_has_checkpoint = any("checkpoint" in str(r.get("asset_type", "")).lower() or "ckpt" in str(r.get("snippet", "")).lower() for r in scannet_original_hits)
    scannet_has_eval = any(str(r.get("asset_type")) == "metric_or_eval_reference" for r in scannet_original_hits)
    scannet_original_found = scannet_has_gmatcher_code and scannet_has_checkpoint and scannet_has_eval

    threed_has_original_code = bool(threed_original_hits)
    threed_has_checkpoint = any("checkpoint" in str(r.get("asset_type", "")).lower() or "ckpt" in str(r.get("snippet", "")).lower() for r in threed_original_hits)
    threed_has_eval = any(str(r.get("asset_type")) == "metric_or_eval_reference" for r in threed_original_hits)
    threed_has_exact_pir = any("pir" in str(r.get("snippet", "")).lower() and "proxy" not in str(r.get("snippet", "")).lower() for r in threed_original_hits)
    threed_original_found = threed_has_original_code and threed_has_checkpoint and threed_has_eval

    external_baselines = []
    for repo in repo_rows:
        if repo.exists and repo.likely_role.startswith(("EXTERNAL", "SUPPORTING")):
            external_baselines.append(repo.name)

    matrix = [
        {
            "dataset": "ScanNet",
            "original_code_found": "yes" if scannet_has_gmatcher_code else "no",
            "original_checkpoint_found": "yes" if scannet_has_checkpoint else "no",
            "original_eval_script_found": "yes" if scannet_has_eval else "partial" if scannet_original_hits else "no",
            "original_data_available": "partial",
            "current_mini_data_usable": "yes",
            "minimal_smoke_possible": "yes" if scannet_original_found else "no",
            "blockers": "" if scannet_original_found else "original GMatcher/ScanNet code-checkpoint-eval bundle not found locally",
            "next_action": "write original-track smoke command" if scannet_original_found else "obtain original ScanNet GMatcher/QuadTree experiment repo/checkpoint or paper artifact link",
        },
        {
            "dataset": "3DMatch",
            "original_code_found": "yes" if threed_has_original_code else "no",
            "original_checkpoint_found": "yes" if threed_has_checkpoint else "no",
            "official_eval_found": "yes" if threed_has_eval else "partial" if threed_original_hits else "no",
            "exact_pir_labels_found": "yes" if threed_has_exact_pir else "no",
            "local_data_usable": "partial",
            "minimal_smoke_possible": "yes" if threed_original_found else "no",
            "blockers": "" if threed_original_found else "original 3DMatch code/checkpoint/eval/labels not complete locally",
            "next_action": "write original-track smoke command" if threed_original_found else "obtain original GeoTransformer/3DMatch checkpoint, official eval, and exact PIR label assets",
        },
    ]
    dashboard = {
        "scannet_original_track_found": scannet_original_found,
        "scannet_original_code_path": "; ".join(sorted({str(r["file_path"]) for r in scannet_original_hits[:10]})),
        "scannet_checkpoint_status": "FOUND" if scannet_has_checkpoint else "MISSING_OR_NOT_ORIGINAL",
        "scannet_eval_status": "FOUND" if scannet_has_eval else "PARTIAL_OR_MISSING",
        "scannet_minimal_smoke_possible": scannet_original_found,
        "scannet_blockers": [] if scannet_original_found else [
            "No complete original ScanNet GMatcher/QuadTree experimental track found locally.",
            "Available LoFTR/SuperGlue/QuadTree assets are external/supporting baselines unless tied to the reference paper's original track.",
        ],
        "threedmatch_original_track_found": threed_original_found,
        "threedmatch_original_code_path": "; ".join(sorted({str(r["file_path"]) for r in threed_original_hits[:10]})),
        "threedmatch_checkpoint_status": "FOUND" if threed_has_checkpoint else "MISSING_OR_NOT_ORIGINAL",
        "threedmatch_eval_status": "FOUND" if threed_has_eval else "PARTIAL_OR_MISSING",
        "threedmatch_exact_pir_label_status": "FOUND" if threed_has_exact_pir else "MISSING_OR_NOT_IDENTIFIED",
        "threedmatch_minimal_smoke_possible": threed_original_found,
        "threedmatch_blockers": [] if threed_original_found else [
            "No complete original 3DMatch code/checkpoint/eval/label bundle found locally.",
            "GeoTransformer/FCGF assets are external baseline assets unless linked to the target paper's original track.",
        ],
        "external_baselines_available": sorted(external_baselines),
        "recommended_next_action": "Request or locate the target paper's official experiment repository/checkpoint links before further method integration claims.",
        "user_approval_needed": [
            "approval to clone/download a specific original-track repo/checkpoint if a trusted link is provided",
            "approval before large checkpoint/data downloads",
        ],
    }
    return matrix, dashboard


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", required=True)
    parser.add_argument("--external_root", required=True)
    parser.add_argument("--stage_outputs", required=True)
    parser.add_argument("--focus_scannet", action="store_true")
    parser.add_argument("--focus_3dmatch", action="store_true")
    parser.add_argument("--skip_mot17", action="store_true")
    parser.add_argument("--no_method_implementation", action="store_true")
    parser.add_argument("--no_fapmatcher_tuning", action="store_true")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    external_root = (repo_root / args.external_root).resolve()
    stage_outputs = (repo_root / args.stage_outputs).resolve()
    output_dir = (repo_root / args.output_dir).resolve()
    ensure_dir(output_dir)

    protected = protected_diff_status(repo_root)
    write_text(output_dir / "stage17a_original_track_definition.md", definition_doc())

    roots = [repo_root / "experiments", external_root, stage_outputs, repo_root]
    rows = search_local(roots)
    stage_b = output_dir / "stage17b_local_search"
    write_csv(stage_b / "local_search_hits.csv", rows)
    write_text(stage_b / "scannet_track_candidates.md", markdown_hits("ScanNet Track Candidates", rows, "ScanNet"))
    write_text(stage_b / "threedmatch_track_candidates.md", markdown_hits("3DMatch Track Candidates", rows, "3DMatch"))
    write_text(stage_b / "local_search_report.md", f"# Local Search Report\n\nTotal hits recorded: {len(rows)}\n")

    trace_rows = trace_references(rows)
    stage_c = output_dir / "stage17c_reference_trace"
    write_csv(stage_c / "reference_trace.csv", trace_rows)
    write_text(stage_c / "original_repo_candidates.md", markdown_hits("Original Repository Candidates From References", trace_rows, "ScanNet") + "\n" + markdown_hits("3DMatch Repository Candidates From References", trace_rows, "3DMatch"))
    checkpoint_rows = [r for r in trace_rows if "checkpoint" in str(r.get("snippet", "")).lower() or "pretrained" in str(r.get("snippet", "")).lower()]
    write_text(stage_c / "checkpoint_link_candidates.md", "\n".join(f"- `{r['file_path']}:{r['line']}` {r['snippet']} {r.get('urls', '')}" for r in checkpoint_rows[:200]) + "\n")
    write_text(stage_c / "reference_trace_report.md", f"# Reference Trace Report\n\nRows: {len(trace_rows)}\nCheckpoint/pretrained references: {len(checkpoint_rows)}\n")

    repo_audits = audit_repos(external_root)
    stage_d = output_dir / "stage17d_cloned_repo_audit"
    write_csv(stage_d / "cloned_repo_audit.csv", [r.__dict__ for r in repo_audits])
    write_text(stage_d / "cloned_repo_audit_report.md", repo_audit_markdown(repo_audits))

    matrix, dash_core = classify_feasibility(rows, repo_audits)
    stage_e = output_dir / "stage17e_feasibility"
    write_csv(stage_e / "original_track_feasibility_matrix.csv", matrix)
    write_text(stage_e / "original_track_feasibility_report.md", "# Original Track Feasibility\n\n" + "\n".join(f"- {r['dataset']}: minimal_smoke_possible={r['minimal_smoke_possible']}; blockers={r['blockers']}" for r in matrix) + "\n")

    dashboard = {
        "protected_source_diff": protected,
        **dash_core,
    }
    write_json(output_dir / "stage17_dashboard.json", dashboard)
    report = [
        "# Stage 17 Original Track Search Report",
        "",
        f"- Protected source diff: `{protected}`",
        f"- ScanNet original track found: `{dashboard['scannet_original_track_found']}`",
        f"- ScanNet checkpoint status: `{dashboard['scannet_checkpoint_status']}`",
        f"- ScanNet eval status: `{dashboard['scannet_eval_status']}`",
        f"- 3DMatch original track found: `{dashboard['threedmatch_original_track_found']}`",
        f"- 3DMatch checkpoint status: `{dashboard['threedmatch_checkpoint_status']}`",
        f"- 3DMatch eval status: `{dashboard['threedmatch_eval_status']}`",
        f"- External baselines available: `{', '.join(dashboard['external_baselines_available'])}`",
        "",
        "## Recommendation",
        "",
        str(dashboard["recommended_next_action"]),
    ]
    write_text(output_dir / "stage17_report.md", "\n".join(report) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
