from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def install_open3d_if_requested(do_install: bool, output_dir: str) -> Dict[str, object]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "open3d_install_log.txt"
    if not do_install:
        log_path.write_text("open3d install not requested.\n", encoding="utf-8")
        return {"install_attempted": False, "install_success": False, "status": "NOT_REQUESTED"}
    proc = subprocess.run([sys.executable, "-m", "pip", "install", "open3d"], text=True, capture_output=True, timeout=600)
    log_path.write_text(proc.stdout + "\nSTDERR:\n" + proc.stderr, encoding="utf-8")
    return {
        "install_attempted": True,
        "install_success": proc.returncode == 0,
        "status": "OK" if proc.returncode == 0 else f"FAILED_RETURN_CODE_{proc.returncode}",
    }


def import_checks() -> List[Dict[str, object]]:
    modules = ["open3d", "torch", "numpy", "scipy", "sklearn", "yaml", "easydict", "einops", "tqdm"]
    rows: List[Dict[str, object]] = []
    for mod in modules:
        try:
            m = importlib.import_module(mod)
            rows.append({
                "module": mod,
                "available": True,
                "version": getattr(m, "__version__", ""),
                "status": "OK",
                "blocker": "",
            })
        except Exception as exc:
            rows.append({
                "module": mod,
                "available": False,
                "version": "",
                "status": f"{type(exc).__name__}: {str(exc)[:200]}",
                "blocker": "MISSING_DEPENDENCY",
            })
    return rows

