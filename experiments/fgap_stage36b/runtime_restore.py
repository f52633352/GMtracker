from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


PACKAGES = ["numpy", "pandas", "scipy", "motmetrics"]
TORCH_PACKAGE = ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows: list[dict[str, Any]], fields: list[str]) -> str:
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(f, "")).replace("\n", " ") for f in fields) + " |")
    return "\n".join(lines) + "\n"


def run_cmd(args: list[str], cwd: Path, timeout: int = 600, env: dict[str, str] | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(args, cwd=str(cwd), text=True, capture_output=True, timeout=timeout, env=env)
        return proc.returncode, (proc.stdout + proc.stderr)
    except FileNotFoundError as exc:
        return 127, repr(exc)
    except subprocess.TimeoutExpired as exc:
        return 124, f"TIMEOUT: {exc}"


def venv_python(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def discover_python_runtime(repo_root: Path, transfer_root: Path, output_dir: Path) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage36b_a_runtime")
    candidates: list[tuple[str, str]] = [("current_codex_runtime", sys.executable)]
    for name in ["py", "python3", "python"]:
        found = shutil.which(name)
        if found:
            candidates.append((name, found))
    for root in [repo_root, transfer_root]:
        if root.exists():
            for py in root.glob("**/python.exe"):
                if ".venv" in str(py).lower() or "venv" in str(py).lower():
                    candidates.append(("existing_venv", str(py)))

    seen = set()
    rows = []
    for label, exe in candidates:
        if exe in seen:
            continue
        seen.add(exe)
        path = Path(exe)
        rc, out = run_cmd([str(path), "-c", "import sys, venv; print(sys.executable); print(sys.version)"], repo_root, timeout=30)
        rows.append({"label": label, "executable": str(path), "exists": path.exists(), "runs": rc == 0, "return_code": rc, "details": out.strip().replace("\n", " | ")[:500]})
    fields = ["label", "executable", "exists", "runs", "return_code", "details"]
    write_csv(stage / "python_runtime_discovery.csv", rows, fields)
    write_text(stage / "python_runtime_report.md", "# Python Runtime Discovery\n\n" + md_table(rows, fields))
    working = next((r for r in rows if r["runs"]), None)
    return {"runtime_rows": rows, "working_python": working["executable"] if working else "", "blocked": working is None}


def create_venv_and_install(repo_root: Path, venv_dir: Path, output_dir: Path, python_exe: str) -> dict[str, Any]:
    stage = ensure_dir(output_dir / "stage36b_b_env")
    local_tmp = ensure_dir(output_dir / "stage36b_tmp")
    child_env = os.environ.copy()
    child_env["TMP"] = str(local_tmp)
    child_env["TEMP"] = str(local_tmp)
    child_env["TMPDIR"] = str(local_tmp)
    child_env["PIP_CACHE_DIR"] = str(ensure_dir(local_tmp / "pip_cache"))
    free = shutil.disk_usage(repo_root.anchor or str(repo_root)).free
    low_space = free < 20 * 1024**3
    log_parts = [
        f"free_disk_bytes={free}",
        "estimated_package_size_risk=torch_cpu_wheel_can_exceed_200MB",
        f"local_temp_dir={local_tmp}",
    ]
    venv_created = False
    dependencies_installed = False
    if low_space:
        log_parts.append("BLOCKED_DISK_SPACE_CRITICALLY_LOW")
    else:
        if not venv_python(venv_dir).exists():
            rc, out = run_cmd([python_exe, "-m", "venv", str(venv_dir)], repo_root, timeout=300, env=child_env)
            log_parts.append("$ python -m venv\n" + out)
            if rc != 0:
                write_text(stage / "dependency_install_log.txt", "\n\n".join(log_parts))
                write_text(stage / "dependency_report.md", "# Dependency Report\n\nVenv creation failed.\n")
                return {"venv_created": False, "dependencies_installed": False, "install_blocker": "BLOCKED_VENV_CREATION_FAILED"}
        venv_created = venv_python(venv_dir).exists()
        py = str(venv_python(venv_dir))
        rc, out = run_cmd([py, "-m", "pip", "--version"], repo_root, timeout=60, env=child_env)
        log_parts.append("$ python -m pip --version\n" + out)
        if rc != 0:
            rc, out = run_cmd([py, "-m", "ensurepip", "--upgrade", "--default-pip"], repo_root, timeout=300, env=child_env)
            log_parts.append("$ python -m ensurepip --upgrade --default-pip\n" + out)
            if rc != 0:
                write_text(stage / "dependency_install_log.txt", "\n\n".join(log_parts))
                write_text(stage / "dependency_report.md", "# Dependency Report\n\nPip bootstrap failed.\n")
                return {"venv_created": venv_created, "dependencies_installed": False, "install_blocker": "BLOCKED_PIP_BOOTSTRAP_FAILED"}
        commands = [
            [py, "-m", "pip", "install", "--upgrade", "pip"],
            [py, "-m", "pip", "install", *PACKAGES],
            [py, "-m", "pip", "install", *TORCH_PACKAGE],
        ]
        dependencies_installed = True
        for command in commands:
            rc, out = run_cmd(command, repo_root, timeout=1800, env=child_env)
            log_parts.append("$ " + " ".join(command) + "\n" + out)
            if rc != 0:
                dependencies_installed = False
                break
    write_text(stage / "dependency_install_log.txt", "\n\n".join(log_parts))
    import_rows = import_check(venv_python(venv_dir), repo_root, stage)
    report = [
        "# Dependency Report",
        "",
        f"- Venv path: `{venv_dir}`",
        f"- Venv created: `{venv_created}`",
        f"- Dependencies installed: `{dependencies_installed}`",
        f"- Free disk bytes before install: `{free}`",
        "",
        md_table(import_rows, ["package", "available", "version_or_error"]),
    ]
    write_text(stage / "dependency_report.md", "\n".join(report))
    required_ok = all(r["available"] for r in import_rows if r["package"] in {"torch", "scipy", "motmetrics", "numpy", "pandas"})
    return {"venv_created": venv_created, "dependencies_installed": dependencies_installed and required_ok, "import_rows": import_rows, "install_blocker": "" if dependencies_installed and required_ok else "BLOCKED_DEPENDENCY_INSTALL_OR_IMPORT_FAILED"}


def import_check(py: Path, repo_root: Path, stage: Path) -> list[dict[str, Any]]:
    rows = []
    local_tmp = ensure_dir(stage.parent / "stage36b_tmp")
    child_env = os.environ.copy()
    child_env["TMP"] = str(local_tmp)
    child_env["TEMP"] = str(local_tmp)
    child_env["TMPDIR"] = str(local_tmp)
    for package in ["torch", "scipy", "motmetrics", "numpy", "pandas"]:
        code = f"import {package}; print(getattr({package}, '__version__', 'version_unknown'))"
        rc, out = run_cmd([str(py), "-c", code], repo_root, timeout=60, env=child_env)
        rows.append({"package": package, "available": rc == 0, "version_or_error": out.strip().replace("\n", " | ")[:500]})
    write_csv(stage / "dependency_import_check.csv", rows, ["package", "available", "version_or_error"])
    return rows
