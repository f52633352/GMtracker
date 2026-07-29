from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, List


def run_command(args: List[str], cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(
        args,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def inspect_setup(geotransformer_root: Path) -> Dict[str, object]:
    setup_path = geotransformer_root / "setup.py"
    text = setup_path.read_text(encoding="utf-8", errors="ignore") if setup_path.exists() else ""
    uses_cuda_extension = "CUDAExtension" in text
    return {
        "setup_py_exists": setup_path.exists(),
        "uses_cuda_extension": uses_cuda_extension,
        "documented_build_command": "python setup.py build develop",
        "expected_module": "geotransformer.ext",
    }


def build_official_extension(
    geotransformer_root: Path,
    env_name: str,
    env_ready: bool,
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    inspection = inspect_setup(geotransformer_root)
    command = ["conda", "run", "-n", env_name, "python", "setup.py", "build", "develop"]
    (output_dir / "official_ext_build_command.txt").write_text(" ".join(command) + "\n", encoding="utf-8")

    if not env_ready:
        (output_dir / "official_ext_build_log.txt").write_text(
            "Official extension build skipped because CUDA environment is not ready.\n",
            encoding="utf-8",
        )
        result = {
            "official_ext_build_attempted": False,
            "official_ext_build_success": False,
            "geotransformer_ext_import_ready": False,
            "blockers": ["CUDA_ENV_NOT_READY"],
            **inspection,
        }
        write_import_check(result, output_dir)
        write_report(result, output_dir)
        return result

    proc = run_command(command, cwd=geotransformer_root, timeout=1800)
    (output_dir / "official_ext_build_log.txt").write_text(
        "STDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr + "\n",
        encoding="utf-8",
    )
    import_proc = run_command(
        ["conda", "run", "-n", env_name, "python", "-c", "import geotransformer.ext; print('OK')"],
        cwd=geotransformer_root,
        timeout=120,
    )
    success = proc.returncode == 0 and import_proc.returncode == 0
    blockers: List[str] = []
    if not success:
        stderr = (proc.stderr + "\n" + import_proc.stderr).lower()
        if "cuda_home" in stderr:
            blockers.append("BLOCKED_CUDA_HOME")
        if "cl.exe" in stderr or "microsoft visual c++" in stderr or "unable to find vcvarsall" in stderr:
            blockers.append("BLOCKED_SYSTEM_COMPILER")
        if "nvcc" in stderr:
            blockers.append("BLOCKED_NVCC_UNAVAILABLE")
        if not blockers:
            blockers.append("BLOCKED_OTHER_BUILD_ERROR")
    result = {
        "official_ext_build_attempted": True,
        "official_ext_build_success": success,
        "geotransformer_ext_import_ready": success,
        "build_returncode": proc.returncode,
        "import_returncode": import_proc.returncode,
        "import_stdout": import_proc.stdout.strip(),
        "import_stderr": import_proc.stderr.strip(),
        "blockers": blockers,
        **inspection,
    }
    write_import_check(result, output_dir)
    write_report(result, output_dir)
    return result


def write_import_check(result: Dict[str, object], output_dir: Path) -> None:
    with (output_dir / "official_ext_import_check.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["module", "status", "details"])
        writer.writeheader()
        writer.writerow(
            {
                "module": "geotransformer.ext",
                "status": "PASS" if result.get("geotransformer_ext_import_ready") else "FAIL_OR_SKIPPED",
                "details": result.get("import_stderr", ";".join(result.get("blockers", []))),
            }
        )


def write_report(result: Dict[str, object], output_dir: Path) -> None:
    report = [
        "# Stage 23 Official Extension Build",
        "",
        f"- setup.py exists: `{result.get('setup_py_exists')}`",
        f"- Uses CUDAExtension: `{result.get('uses_cuda_extension')}`",
        f"- Build attempted: `{result.get('official_ext_build_attempted')}`",
        f"- Build success: `{result.get('official_ext_build_success')}`",
        f"- Import ready: `{result.get('geotransformer_ext_import_ready')}`",
        f"- Blockers: `{', '.join(result.get('blockers', [])) or 'none'}`",
    ]
    (output_dir / "official_ext_build_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (output_dir / "official_ext_build_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

