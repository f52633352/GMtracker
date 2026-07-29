from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List


def run_cmd(command: List[str], cwd: Path | None = None, timeout: int = 30) -> Dict[str, object]:
    try:
        proc = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        return {
            "command": " ".join(command),
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:  # noqa: BLE001
        return {"command": " ".join(command), "returncode": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def audit_cuda(geotransformer_root: Path) -> Dict[str, object]:
    nvidia_smi = shutil.which("nvidia-smi")
    nvcc = shutil.which("nvcc")
    conda = shutil.which("conda")
    torch_probe = run_cmd(
        [
            "python",
            "-c",
            "import torch,sys; print(sys.version.split()[0]); print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)",
        ]
    )
    conda_probe = {"stdout": "", "stderr": "", "returncode": -1}
    if conda:
        conda_probe = run_cmd(
            [
                conda,
                "run",
                "-n",
                "geotransformer_py38",
                "python",
                "-c",
                "import torch,sys; print(sys.version.split()[0]); print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)",
            ],
            timeout=60,
        )
    setup_py = geotransformer_root / "setup.py"
    setup_text = setup_py.read_text(encoding="utf-8", errors="ignore") if setup_py.exists() else ""
    return {
        "os": platform.platform(),
        "nvidia_smi_path": nvidia_smi or "",
        "nvidia_smi_available": bool(nvidia_smi),
        "nvidia_smi_output": run_cmd([nvidia_smi], timeout=20)["stdout"][:1000] if nvidia_smi else "",
        "nvcc_path": nvcc or "",
        "nvcc_available": bool(nvcc),
        "nvcc_output": run_cmd([nvcc, "--version"], timeout=20)["stdout"][:1000] if nvcc else "",
        "CUDA_HOME": os.environ.get("CUDA_HOME", ""),
        "CUDA_HOME_set": bool(os.environ.get("CUDA_HOME")),
        "current_python_torch_probe": torch_probe["stdout"].replace("\n", " | "),
        "geotransformer_env_torch_probe": str(conda_probe.get("stdout", "")).replace("\n", " | "),
        "setup_uses_CUDAExtension": "CUDAExtension" in setup_text,
        "setup_uses_CppExtension": "CppExtension" in setup_text,
        "documented_build_command": "python setup.py build develop",
    }


def classify_cuda_route(row: Dict[str, object]) -> str:
    env_probe = str(row.get("geotransformer_env_torch_probe", "")).lower()
    cuda_torch = "true" in env_probe and "none" not in env_probe
    if row.get("nvidia_smi_available") and row.get("nvcc_available") and row.get("CUDA_HOME_set") and cuda_torch:
        return "OFFICIAL_CUDA_ROUTE_READY"
    if row.get("nvidia_smi_available") or row.get("nvcc_available") or row.get("CUDA_HOME_set"):
        return "OFFICIAL_CUDA_ROUTE_POSSIBLE_WITH_APPROVAL"
    return "OFFICIAL_CUDA_ROUTE_NOT_AVAILABLE_CURRENT_MACHINE"


def cuda_report(row: Dict[str, object], status: str) -> str:
    return "\n".join(
        [
            "# CUDA Feasibility Gate",
            "",
            f"- Status: `{status}`",
            f"- OS: `{row['os']}`",
            f"- `nvidia-smi` available: `{str(row['nvidia_smi_available']).lower()}`",
            f"- `nvcc` available: `{str(row['nvcc_available']).lower()}`",
            f"- `CUDA_HOME` set: `{str(row['CUDA_HOME_set']).lower()}`",
            f"- GeoTransformer env torch probe: `{row['geotransformer_env_torch_probe']}`",
            f"- setup.py uses CUDAExtension: `{str(row['setup_uses_CUDAExtension']).lower()}`",
            "",
            "No CUDA/toolchain installation or torch replacement was performed.",
        ]
    ) + "\n"
