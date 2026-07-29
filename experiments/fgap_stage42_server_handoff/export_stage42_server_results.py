from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage42_server_handoff.server_env_audit import default_layout


EXCLUDE_PARTS = {"__pycache__", ".git", "data", "weights", "checkpoints"}


def should_include(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDE_PARTS for part in rel.parts):
        return False
    if path.suffix.lower() in {".pth", ".pt", ".ckpt", ".bin", ".npy", ".npz"} and path.stat().st_size > 5_000_000:
        return False
    return path.is_file()


def export_results(output_root: Path, export_path: Path) -> Dict[str, object]:
    files: List[Dict[str, object]] = []
    export_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(export_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if output_root.exists():
            for path in output_root.rglob("*"):
                if should_include(path, output_root):
                    arc = path.relative_to(output_root).as_posix()
                    zf.write(path, arc)
                    files.append({"path": arc, "bytes": path.stat().st_size})
    manifest = {
        "export_path": str(export_path),
        "output_root": str(output_root),
        "included_file_count": len(files),
        "included_files": files,
        "excluded_policy": sorted(EXCLUDE_PARTS),
    }
    manifest_path = export_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> int:
    layout = default_layout()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=layout["OUTPUT_ROOT"])
    parser.add_argument("--export_path", default=None)
    args = parser.parse_args()
    output_root = Path(args.output_root)
    export_path = Path(args.export_path) if args.export_path else output_root / "stage42b_server_results_for_windows.zip"
    manifest = export_results(output_root, export_path)
    print(json.dumps({"export_path": manifest["export_path"], "included_file_count": manifest["included_file_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

