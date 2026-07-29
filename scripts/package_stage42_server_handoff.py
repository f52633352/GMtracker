from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List


INCLUDE_PATHS = [
    "experiments/fgap_stage42_server_handoff",
    "server_scripts",
    "scripts/package_stage42_server_handoff.py",
]

SUMMARY_FILES = [
    "outputs/fgap_stage42a_official_3dmatch_completion/stage42a_dashboard.json",
    "outputs/fgap_stage42a_official_3dmatch_completion/stage42a_a_audit/official_3dmatch_route_audit.md",
    "outputs/fgap_stage42a_official_3dmatch_completion/stage42a_d_tables/final_3dmatch_stage42a_official_route_table.md",
    "outputs/fgap_stage42a_official_3dmatch_completion/stage42a_e_claims/paper_safe_3dmatch_claims.md",
    "outputs/fgap_stage41a_metric_coverage_patch/stage41a_e_3dmatch_table/final_3dmatch_metric_complete_table.md",
    "outputs/fgap_stage41a_metric_coverage_patch/stage41a_f_missing_metrics/final_missing_metric_reason_table.md",
]

EXCLUDED_NAMES = {".git", "__pycache__", "data", "weights", "checkpoints", "npytrain_gt", "npy", "downloads"}
EXCLUDED_SUFFIXES = {".pth", ".pt", ".ckpt", ".bin", ".npy", ".npz", ".pkl"}


def protected_diff_status(repo_root: Path) -> str:
    protected = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]
    proc = subprocess.run(["git", "diff", "--", *protected], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def iter_files(repo_root: Path, rel_paths: Iterable[str]) -> Iterable[Path]:
    for rel in rel_paths:
        path = repo_root / rel
        if path.is_file():
            yield path
        elif path.is_dir():
            for child in path.rglob("*"):
                if child.is_file():
                    yield child


def allowed(path: Path, repo_root: Path) -> bool:
    rel = path.relative_to(repo_root)
    if any(part in EXCLUDED_NAMES for part in rel.parts):
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if path.stat().st_size > 2_000_000:
        return False
    return True


def package(repo_root: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "GMTracker_3DMatch_server_handoff.zip"
    included: List[Dict[str, object]] = []
    excluded: List[Dict[str, object]] = []
    candidate_paths = list(iter_files(repo_root, INCLUDE_PATHS)) + [repo_root / f for f in SUMMARY_FILES]
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(set(candidate_paths)):
            if not path.exists():
                excluded.append({"path": str(path.relative_to(repo_root)), "reason": "missing_optional_summary"})
                continue
            rel = path.relative_to(repo_root).as_posix()
            if allowed(path, repo_root):
                zf.write(path, rel)
                included.append({"path": rel, "bytes": path.stat().st_size})
            else:
                excluded.append({"path": rel, "reason": "excluded_by_policy"})
    protected_status = protected_diff_status(repo_root)
    generated_entries = [
        {"path": "handoff_manifest.json", "bytes": "generated"},
        {"path": "handoff_report.md", "bytes": "generated"},
        {"path": "protected_source_diff_status.txt", "bytes": "generated"},
    ]
    manifest = {
        "zip_path": str(zip_path),
        "included_file_count": len(included) + len(generated_entries),
        "included_files": included + generated_entries,
        "excluded_files": excluded,
        "excluded_policy": {
            "names": sorted(EXCLUDED_NAMES),
            "suffixes": sorted(EXCLUDED_SUFFIXES),
            "max_file_bytes": 2_000_000,
        },
        "protected_source_diff_status": protected_status,
        "notes": [
            "No datasets, checkpoints, credentials, .git directory, __pycache__, or large binary outputs are included.",
            "CPU-smoke summaries are included only as context and must not be treated as official 3DMatch.",
        ],
    }
    (output_dir / "handoff_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "protected_source_diff_status.txt").write_text(protected_status + "\n", encoding="utf-8")
    report = [
        "# Stage42 Server Handoff Package",
        "",
        f"- zip: `{zip_path}`",
        f"- included files: `{manifest['included_file_count']}`",
        f"- protected source diff: `{protected_status}`",
        "",
        "## First Server Commands",
        "",
        "Beginner guide inside the zip:",
        "",
        "```bash",
        "cat server_scripts/QUICK_START_BEGINNER.md",
        "```",
        "",
        "```bash",
        "export REMOTE_ROOT=\"/scratch/$USER/fapmatcher_3dmatch\"",
        "export GMTRACKER_ROOT=\"$REMOTE_ROOT/GMTracker\"",
        "export GEOTRANSFORMER_ROOT=\"$REMOTE_ROOT/external/GeoTransformer\"",
        "export THREEDMATCH_ROOT=\"$GEOTRANSFORMER_ROOT/data/3DMatch\"",
        "export OUTPUT_ROOT=\"$GMTRACKER_ROOT/outputs/fgap_stage42b_linux_geotransformer_runtime_restore\"",
        "export CONDA_ENV_NAME=\"geotransformer38\"",
        "export CUDA_VISIBLE_DEVICES=\"0\"",
        "cd \"$GMTRACKER_ROOT\"",
        "ls server_scripts",
        "ls experiments/fgap_stage42_server_handoff",
        "bash server_scripts/00_check_login_node.sh",
        "bash server_scripts/01_check_gpu_and_modules.sh",
        "bash server_scripts/02_create_conda_env_geotransformer38.sh",
        "conda activate geotransformer38",
        "bash server_scripts/03_install_geotransformer_and_build_ext.sh",
        "bash server_scripts/04_check_3dmatch_layout.sh",
        "```",
        "",
        "If either `ls` check fails, run:",
        "",
        "```bash",
        "find \"$REMOTE_ROOT\" -maxdepth 4 -name \"QUICK_START_BEGINNER.md\"",
        "```",
        "",
        "Do not run the official baseline until the asset and environment audits pass.",
        "",
        "Required server assets remain external to the zip: official GeoTransformer repo, official 3DMatch `.pth` layout, and `geotransformer-3dmatch.pth.tar`.",
    ]
    (output_dir / "handoff_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    with zipfile.ZipFile(zip_path, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(output_dir / "handoff_manifest.json", "handoff_manifest.json")
        zf.write(output_dir / "handoff_report.md", "handoff_report.md")
        zf.write(output_dir / "protected_source_diff_status.txt", "protected_source_diff_status.txt")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_root", default=".")
    parser.add_argument("--output_dir", default="outputs/fgap_stage42_server_handoff_package")
    args = parser.parse_args()
    manifest = package(Path(args.repo_root).resolve(), Path(args.repo_root).resolve() / args.output_dir)
    print(json.dumps({"zip_path": manifest["zip_path"], "included_file_count": manifest["included_file_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
