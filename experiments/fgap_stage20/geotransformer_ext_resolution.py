from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def audit_cuda_toolchain() -> Dict[str, object]:
    import torch

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_version_cuda": str(torch.version.cuda),
        "cuda_home": os.environ.get("CUDA_HOME", ""),
        "cuda_home_set": bool(os.environ.get("CUDA_HOME")),
        "nvcc_path": shutil.which("nvcc") or "",
        "nvcc_available": bool(shutil.which("nvcc")),
        "cl_path": shutil.which("cl") or "",
        "cl_available": bool(shutil.which("cl")),
        "gcc_path": shutil.which("gcc") or "",
        "gcc_available": bool(shutil.which("gcc")),
        "current_torch_cpu_only": torch.version.cuda is None and not torch.cuda.is_available(),
    }


def nvcc_version() -> str:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return ""
    proc = subprocess.run([nvcc, "--version"], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return (proc.stdout + proc.stderr).strip()


def cuda_audit_report(row: Dict[str, object]) -> str:
    lines = [
        "# CUDA / Toolchain Audit",
        "",
        f"- Python: `{row['python_version']}`",
        f"- Platform: `{row['platform']}`",
        f"- Torch: `{row['torch_version']}`",
        f"- Torch CUDA available: `{str(row['torch_cuda_available']).lower()}`",
        f"- Torch CUDA version: `{row['torch_version_cuda']}`",
        f"- CUDA_HOME set: `{str(row['cuda_home_set']).lower()}`",
        f"- nvcc available: `{str(row['nvcc_available']).lower()}`",
        f"- cl available: `{str(row['cl_available']).lower()}`",
        f"- gcc available: `{str(row['gcc_available']).lower()}`",
        f"- Current torch appears CPU-only: `{str(row['current_torch_cpu_only']).lower()}`",
    ]
    return "\n".join(lines) + "\n"


def inspect_extension_sources(geotransformer_root: Path) -> Dict[str, object]:
    setup_py = geotransformer_root / "setup.py"
    setup_text = setup_py.read_text(encoding="utf-8", errors="ignore") if setup_py.exists() else ""
    ops_root = geotransformer_root / "geotransformer" / "modules" / "ops"
    extension_root = geotransformer_root / "geotransformer" / "extensions"
    wrappers = sorted(ops_root.glob("*.py")) if ops_root.exists() else []
    imports = []
    operators = []
    for path in wrappers:
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "geotransformer.ext" in text:
            imports.append({"file": str(path), "imports_ext": True})
        if "grid_subsampling" in text:
            operators.append({"operator": "grid_subsampling", "wrapper": str(path), "cpu_wrapper_comment": "implemented on CPU" in text})
        if "radius_neighbors" in text:
            operators.append({"operator": "radius_neighbors", "wrapper": str(path), "cpu_wrapper_comment": "implemented on CPU" in text})

    source_files = []
    if extension_root.exists():
        source_files = [str(path.relative_to(geotransformer_root)) for path in extension_root.rglob("*") if path.is_file()]

    classification = "CPU_ADAPTER_FEASIBLE"
    if "CUDAExtension" in setup_text and not operators:
        classification = "CUDA_REQUIRED_NO_CPU_PATH"

    return {
        "setup_py": str(setup_py),
        "uses_cuda_extension": "CUDAExtension" in setup_text,
        "uses_cpp_extension": "CppExtension" in setup_text,
        "source_files": source_files,
        "ext_imports": imports,
        "operators": operators,
        "classification": classification,
        "notes": "Only grid_subsampling and radius_neighbors wrappers import geotransformer.ext; both wrappers state CPU implementation.",
    }


def operator_inventory_rows(info: Dict[str, object]) -> List[Dict[str, object]]:
    rows = []
    for op in info["operators"]:
        rows.append(
            {
                "operator": op["operator"],
                "wrapper": op["wrapper"],
                "cpu_wrapper_comment": op["cpu_wrapper_comment"],
                "adapter_strategy": "sklearn/open3d/numpy CPU smoke equivalent",
            }
        )
    return rows


def import_trace_rows(info: Dict[str, object]) -> List[Dict[str, object]]:
    return [{"file": row["file"], "imports_geotransformer_ext": row["imports_ext"]} for row in info["ext_imports"]]


def cpu_feasibility_report(info: Dict[str, object]) -> str:
    lines = [
        "# CPU Feasibility Report",
        "",
        f"- Classification: `{info['classification']}`",
        f"- setup.py uses CUDAExtension: `{str(info['uses_cuda_extension']).lower()}`",
        f"- setup.py uses CppExtension: `{str(info['uses_cpp_extension']).lower()}`",
        f"- Notes: {info['notes']}",
        "",
        "Stage 20F may use `GEOTRANSFORMER_CPU_SMOKE_ADAPTER` for minimal smoke only. This is not an official benchmark path.",
    ]
    return "\n".join(lines) + "\n"
