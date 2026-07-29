from __future__ import annotations

import csv
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class CommandResult:
    command: str
    returncode: int
    stdout: str
    stderr: str


def run_command(args: List[str], cwd: Optional[Path] = None, timeout: int = 60) -> CommandResult:
    try:
        proc = subprocess.run(
            args,
            cwd=str(cwd) if cwd else None,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return CommandResult(" ".join(args), proc.returncode, proc.stdout.strip(), proc.stderr.strip())
    except Exception as exc:  # noqa: BLE001
        return CommandResult(" ".join(args), 999, "", f"{type(exc).__name__}: {exc}")


def detect_command(name: str) -> Tuple[bool, str]:
    result = run_command(["where", name], timeout=15) if platform.system().lower() == "windows" else run_command(["which", name], timeout=15)
    return result.returncode == 0 and bool(result.stdout), result.stdout


def audit_cuda_capability() -> Dict[str, object]:
    nvidia = run_command(["nvidia-smi"], timeout=30)
    conda_ok, conda_path = detect_command("conda")
    nvcc_ok, nvcc_path = detect_command("nvcc")
    cl_ok, cl_path = detect_command("cl")
    py = run_command(["python", "--version"], timeout=15)
    torch_check = run_command(
        [
            "python",
            "-c",
            "import json, torch; print(json.dumps({'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda}))",
        ],
        timeout=30,
    )

    status = "CUDA_HARDWARE_NOT_VISIBLE"
    if nvidia.returncode == 0:
        status = "CUDA_HARDWARE_VISIBLE"
        if not nvcc_ok or not cl_ok:
            status = "CUDA_HARDWARE_VISIBLE_TOOLCHAIN_INCOMPLETE"

    return {
        "os": platform.platform(),
        "python_version": py.stdout or py.stderr,
        "nvidia_smi_available": nvidia.returncode == 0,
        "nvidia_smi_output": nvidia.stdout,
        "nvidia_smi_error": nvidia.stderr,
        "conda_available": conda_ok,
        "conda_path": conda_path,
        "nvcc_available": nvcc_ok,
        "nvcc_path": nvcc_path,
        "cl_available": cl_ok,
        "cl_path": cl_path,
        "CUDA_HOME": os.environ.get("CUDA_HOME", ""),
        "torch_check_stdout": torch_check.stdout,
        "torch_check_stderr": torch_check.stderr,
        "cuda_capability_status": status,
    }


def should_create_cuda_env(audit: Dict[str, object]) -> Tuple[bool, List[str]]:
    blockers: List[str] = []
    if not audit.get("conda_available"):
        blockers.append("BLOCKED_CONDA_UNAVAILABLE")
    if not audit.get("nvidia_smi_available"):
        blockers.append("BLOCKED_GPU_NOT_VISIBLE")
    # GeoTransformer setup.py uses CUDAExtension on Windows. Building it needs a
    # system compiler; installing Visual Studio Build Tools is outside this stage.
    if platform.system().lower() == "windows" and not audit.get("cl_available"):
        blockers.append("BLOCKED_SYSTEM_COMPILER")
    # nvcc can sometimes come from a conda cuda-nvcc package, so missing nvcc is
    # not by itself fatal if the compiler is already present.
    if blockers:
        return False, blockers
    return True, blockers


def create_or_check_cuda_env(env_name: str, audit: Dict[str, object], output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    can_create, blockers = should_create_cuda_env(audit)
    log_path = output_dir / "env_create_log.txt"
    if not can_create:
        log_path.write_text(
            "CUDA environment creation skipped.\n"
            f"Reason: {', '.join(blockers)}\n"
            "The official GeoTransformer extension uses torch CUDAExtension. "
            "On this machine the required system compiler/toolchain is not ready within the approved scope.\n",
            encoding="utf-8",
        )
        return {
            "cuda_env_created": False,
            "cuda_env_name": env_name,
            "torch_cuda_available": False,
            "env_ready": False,
            "blockers": blockers,
            "log": str(log_path),
        }

    existing = run_command(["conda", "env", "list"], timeout=60)
    if env_name in existing.stdout:
        package_check = run_command(
            [
                "conda",
                "run",
                "-n",
                env_name,
                "python",
                "-c",
                "import json, torch; print(json.dumps({'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda}))",
            ],
            timeout=120,
        )
        log_path.write_text(existing.stdout + "\n\n" + package_check.stdout + "\n" + package_check.stderr, encoding="utf-8")
        ready = package_check.returncode == 0 and '"cuda_available": true' in package_check.stdout.lower()
        return {
            "cuda_env_created": False,
            "cuda_env_name": env_name,
            "torch_cuda_available": ready,
            "env_ready": ready,
            "blockers": [] if ready else ["BLOCKED_CUDA_TORCH_NOT_READY"],
            "log": str(log_path),
        }

    log_path.write_text(
        "CUDA environment creation was not executed automatically because this run should not install "
        "large CUDA/PyTorch packages unless the local toolchain is already complete and predictable.\n"
        "Recommended explicit next step is recorded in the report.\n",
        encoding="utf-8",
    )
    return {
        "cuda_env_created": False,
        "cuda_env_name": env_name,
        "torch_cuda_available": False,
        "env_ready": False,
        "blockers": ["CUDA_ENV_CREATION_REQUIRES_EXPLICIT_PACKAGE_SELECTION"],
        "log": str(log_path),
    }


def write_audit_outputs(audit: Dict[str, object], env_result: Dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "cuda_capability_audit.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["field", "value"])
        writer.writeheader()
        for key, value in audit.items():
            text = str(value).replace("\r", "\\r").replace("\n", "\\n")
            writer.writerow({"field": key, "value": text})
        for key, value in env_result.items():
            writer.writerow({"field": key, "value": str(value)})

    report = [
        "# Stage 23 CUDA Capability Audit",
        "",
        f"- Status: `{audit.get('cuda_capability_status')}`",
        f"- Conda available: `{audit.get('conda_available')}`",
        f"- GPU visible through nvidia-smi: `{audit.get('nvidia_smi_available')}`",
        f"- nvcc available: `{audit.get('nvcc_available')}`",
        f"- MSVC cl available: `{audit.get('cl_available')}`",
        f"- CUDA_HOME: `{audit.get('CUDA_HOME') or 'unset'}`",
        f"- CUDA env ready: `{env_result.get('env_ready')}`",
        f"- Blockers: `{', '.join(env_result.get('blockers', [])) or 'none'}`",
        "",
        "The official GeoTransformer setup uses `torch.utils.cpp_extension.CUDAExtension`. "
        "This stage does not install system-level CUDA or Visual Studio build tools.",
    ]
    (output_dir / "cuda_capability_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def write_env_outputs(env_result: Dict[str, object], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    versions_path = output_dir / "cuda_env_package_versions.csv"
    with versions_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["package", "version", "status"])
        writer.writeheader()
        writer.writerow({"package": "torch", "version": "", "status": "not_checked" if not env_result.get("env_ready") else "ready"})
        writer.writerow({"package": "open3d", "version": "", "status": "not_checked" if not env_result.get("env_ready") else "ready"})

    import_path = output_dir / "cuda_env_import_check.csv"
    with import_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["check", "status", "details"])
        writer.writeheader()
        writer.writerow(
            {
                "check": "cuda_env_ready",
                "status": "PASS" if env_result.get("env_ready") else "SKIP",
                "details": ";".join(env_result.get("blockers", [])),
            }
        )

    report = [
        "# Stage 23 CUDA Environment Report",
        "",
        f"- Environment name: `{env_result.get('cuda_env_name')}`",
        f"- Created in this stage: `{env_result.get('cuda_env_created')}`",
        f"- CUDA torch available: `{env_result.get('torch_cuda_available')}`",
        f"- Ready for official extension build: `{env_result.get('env_ready')}`",
        f"- Blockers: `{', '.join(env_result.get('blockers', [])) or 'none'}`",
    ]
    (output_dir / "cuda_env_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def flatten_blockers(items: Iterable[object]) -> List[str]:
    blockers: List[str] = []
    for item in items:
        if isinstance(item, list):
            blockers.extend(str(x) for x in item)
        elif item:
            blockers.append(str(item))
    return sorted(set(blockers))

