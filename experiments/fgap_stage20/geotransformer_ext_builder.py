from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def inspect_extension(geotransformer_root: Path) -> Dict[str, object]:
    setup_path = geotransformer_root / "setup.py"
    readme_path = geotransformer_root / "README.md"
    setup_text = setup_path.read_text(encoding="utf-8", errors="ignore") if setup_path.exists() else ""
    readme_text = readme_path.read_text(encoding="utf-8", errors="ignore") if readme_path.exists() else ""

    source_files = []
    ext_root = geotransformer_root / "geotransformer" / "extensions"
    if ext_root.exists():
        source_files = [str(path.relative_to(geotransformer_root)) for path in ext_root.rglob("*") if path.is_file()]

    return {
        "setup_py": str(setup_path),
        "setup_py_exists": setup_path.exists(),
        "expected_module_name": "geotransformer.ext",
        "uses_cuda_extension": "CUDAExtension" in setup_text,
        "uses_cpp_extension": "CppExtension" in setup_text,
        "source_files": source_files,
        "documented_build_command": "python setup.py build develop" if "python setup.py build develop" in readme_text else "",
        "cpu_sources_present": any("extensions/cpu" in item.replace("\\", "/") for item in source_files),
        "cuda_sources_present": any("/cuda/" in item.replace("\\", "/").lower() for item in source_files),
        "compiler_cl": bool(shutil.which("cl")),
        "compiler_gcc": bool(shutil.which("gcc")),
        "compiler_gxx": bool(shutil.which("g++")),
        "cuda_required_by_setup": "CUDAExtension" in setup_text,
        "cpu_build_possible_without_patch": False if "CUDAExtension" in setup_text else True,
    }


def inspection_markdown(info: Dict[str, object]) -> str:
    lines = [
        "# GeoTransformer Native Extension Build Inspection",
        "",
        f"- Expected module: `{info['expected_module_name']}`",
        f"- setup.py exists: `{str(info['setup_py_exists']).lower()}`",
        f"- Uses `CUDAExtension`: `{str(info['uses_cuda_extension']).lower()}`",
        f"- Uses `CppExtension`: `{str(info['uses_cpp_extension']).lower()}`",
        f"- CPU sources present: `{str(info['cpu_sources_present']).lower()}`",
        f"- CUDA sources present: `{str(info['cuda_sources_present']).lower()}`",
        f"- Documented build command: `{info['documented_build_command'] or 'not found'}`",
        f"- `cl` available: `{str(info['compiler_cl']).lower()}`",
        f"- `gcc` available: `{str(info['compiler_gcc']).lower()}`",
        f"- `g++` available: `{str(info['compiler_gxx']).lower()}`",
        "",
        "The cloned repo's `setup.py` declares `CUDAExtension`, so a no-patch CPU-only build is not assumed.",
    ]
    return "\n".join(lines) + "\n"


def run_conda_python(env_name: str, geotransformer_root: Path, args: List[str], timeout_sec: int = 300) -> Dict[str, object]:
    command = ["conda", "run", "-n", env_name, "python", *args]
    proc = subprocess.run(
        command,
        cwd=geotransformer_root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_sec,
    )
    return {
        "command": " ".join(command),
        "cwd": str(geotransformer_root),
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def classify_build_failure(stdout: str, stderr: str) -> str:
    text = (stdout + "\n" + stderr).lower()
    if "cuda_home" in text or "cuda" in text and ("not set" in text or "not found" in text or "no cuda" in text):
        return "BLOCKED_CUDA_EXTENSION_REQUIRED"
    if "microsoft visual c++" in text or "unable to find vcvarsall" in text or "compiler" in text and "failed" in text:
        return "BLOCKED_NO_COMPILER"
    if "windows" in text and ("error" in text or "failed" in text):
        return "BLOCKED_WINDOWS_BUILD"
    if "no such file or directory" in text and (".h" in text or "include" in text):
        return "BLOCKED_MISSING_HEADER"
    if "torch" in text and ("extension" in text or "cpp_extension" in text):
        return "BLOCKED_TORCH_EXTENSION_API"
    return "BLOCKED_OTHER_BUILD_ERROR"


def import_ext_check(env_name: str, geotransformer_root: Path) -> Dict[str, object]:
    code = "import geotransformer.ext as ext; print('IMPORT_OK'); print(ext)"
    return run_conda_python(env_name, geotransformer_root, ["-c", code], timeout_sec=60)


def find_built_extensions(geotransformer_root: Path) -> List[str]:
    patterns = ["*.pyd", "*.so", "*.dll"]
    hits: List[str] = []
    for pattern in patterns:
        hits.extend(str(path.relative_to(geotransformer_root)) for path in geotransformer_root.rglob(pattern))
    return sorted(hits)
