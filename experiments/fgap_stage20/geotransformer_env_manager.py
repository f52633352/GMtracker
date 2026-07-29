from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Sequence


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]], fieldnames: Sequence[str] | None = None) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys or ["empty"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def run_cmd(cmd: List[str], cwd: str | None = None, timeout: int = 600) -> Dict[str, object]:
    try:
        proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
        return {
            "cmd": " ".join(cmd),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "ok": proc.returncode == 0,
        }
    except Exception as exc:
        return {
            "cmd": " ".join(cmd),
            "returncode": -1,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "ok": False,
        }


def conda_available() -> bool:
    return bool(run_cmd(["conda", "--version"], timeout=30)["ok"])


def conda_env_exists(env_name: str) -> bool:
    out = run_cmd(["conda", "env", "list"], timeout=60)
    return out["ok"] and env_name in str(out["stdout"])


def conda_python_version(env_name: str) -> str:
    out = run_cmd(["conda", "run", "-n", env_name, "python", "--version"], timeout=60)
    return (str(out["stdout"]) + str(out["stderr"])).strip()


def create_env_if_possible(env_name: str, output_dir: Path, create: bool) -> Dict[str, object]:
    ensure_dir(output_dir)
    plan_lines = [
        "# GeoTransformer Environment Plan",
        "",
        "- Recommended by GeoTransformer README: Python 3.8, PyTorch 1.7.1, CUDA 11.x, Open3D 0.11.2.",
        "- Current stage avoids system-level packages and CUDA compilation.",
        "- Prefer isolated conda env `geotransformer_py38` if conda is available.",
        "- Smoke remains blocked if the isolated env cannot import Open3D/GeoTransformer dependencies.",
    ]
    write_text(output_dir / "geotransformer_env_plan.md", "\n".join(plan_lines) + "\n")
    rows = []
    conda_ok = conda_available()
    rows.append({"check": "conda_available", "value": conda_ok, "status": "OK" if conda_ok else "PY38_ENV_UNAVAILABLE"})
    if not conda_ok:
        write_csv(output_dir / "environment_check.csv", rows)
        write_text(output_dir / "install_log.txt", "conda not available; environment creation skipped.\n")
        return {"isolated_env_created": False, "env_exists": False, "python_version": "", "status": "PY38_ENV_UNAVAILABLE"}
    exists_before = conda_env_exists(env_name)
    rows.append({"check": "env_exists_before", "value": exists_before, "status": "OK" if exists_before else "MISSING"})
    log_chunks = []
    created = False
    if create and not exists_before:
        result = run_cmd(["conda", "create", "-n", env_name, "python=3.8", "-y"], timeout=1200)
        log_chunks.append("CREATE_ENV\n" + result["stdout"] + "\nSTDERR:\n" + result["stderr"])
        created = bool(result["ok"])
    exists_after = conda_env_exists(env_name)
    py_version = conda_python_version(env_name) if exists_after else ""
    rows.append({"check": "env_exists_after", "value": exists_after, "status": "OK" if exists_after else "FAILED"})
    rows.append({"check": "python_version", "value": py_version, "status": "OK" if "3.8" in py_version else "VERSION_MISMATCH"})
    write_csv(output_dir / "environment_check.csv", rows)
    write_text(output_dir / "install_log.txt", "\n\n".join(log_chunks) if log_chunks else "No env creation needed or requested.\n")
    return {"isolated_env_created": created, "env_exists": exists_after, "python_version": py_version, "status": "OK" if exists_after else "PY38_ENV_UNAVAILABLE"}


def install_deps_in_env(env_name: str, geotransformer_root: str, output_dir: Path, install_open3d: bool) -> Dict[str, object]:
    ensure_dir(output_dir)
    logs = []
    if not conda_env_exists(env_name):
        write_text(output_dir / "env_report.md", "Environment does not exist; dependency install skipped.\n")
        return {"open3d_install_attempted": False, "dependency_install_status": "ENV_MISSING"}
    req = Path(geotransformer_root) / "requirements.txt"
    if req.exists():
        # Install requirements except the pinned old open3d; Open3D is handled separately.
        filtered = output_dir / "requirements_stage20c_filtered.txt"
        lines = []
        for line in req.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.strip().lower().startswith("open3d"):
                continue
            if line.strip():
                lines.append(line.strip())
        filtered.write_text("\n".join(lines) + "\n", encoding="utf-8")
        result = run_cmd(["conda", "run", "-n", env_name, "python", "-m", "pip", "install", "-r", str(filtered)], timeout=1200)
        logs.append("INSTALL_REQUIREMENTS\n" + result["stdout"] + "\nSTDERR:\n" + result["stderr"])
    yaml_result = run_cmd(["conda", "run", "-n", env_name, "python", "-m", "pip", "install", "PyYAML"], timeout=600)
    logs.append("INSTALL_PYYAML\n" + yaml_result["stdout"] + "\nSTDERR:\n" + yaml_result["stderr"])
    open3d_result = {"ok": False, "stdout": "", "stderr": "not requested"}
    if install_open3d:
        # Try unpinned first for Python 3.8 compatibility, then the README pin if needed.
        open3d_result = run_cmd(["conda", "run", "-n", env_name, "python", "-m", "pip", "install", "open3d"], timeout=1200)
        logs.append("INSTALL_OPEN3D\n" + open3d_result["stdout"] + "\nSTDERR:\n" + open3d_result["stderr"])
        if not open3d_result["ok"]:
            pinned = run_cmd(["conda", "run", "-n", env_name, "python", "-m", "pip", "install", "open3d==0.11.2"], timeout=1200)
            logs.append("INSTALL_OPEN3D_PINNED_0.11.2\n" + pinned["stdout"] + "\nSTDERR:\n" + pinned["stderr"])
            open3d_result = pinned
    write_text(output_dir / "env_report.md", "\n\n".join(logs) if logs else "No dependency installation attempted.\n")
    return {"open3d_install_attempted": install_open3d, "dependency_install_status": "OK" if open3d_result["ok"] else "OPEN3D_INSTALL_FAILED"}


def env_import_check(env_name: str, geotransformer_root: str, checkpoint_path: str, output_dir: Path) -> Dict[str, object]:
    ensure_dir(output_dir)
    script = output_dir / "import_checkpoint_probe.py"
    script.write_text(
        """
import csv, os, sys, traceback, torch
repo = os.environ.get('GEOTRANSFORMER_ROOT')
if repo and repo not in sys.path:
    sys.path.insert(0, repo)
mods = ['open3d', 'torch', 'numpy', 'scipy', 'sklearn', 'yaml', 'easydict']
rows = []
for mod in mods:
    try:
        m = __import__(mod)
        rows.append({'module': mod, 'available': True, 'version': getattr(m, '__version__', ''), 'status': 'OK'})
    except Exception as exc:
        rows.append({'module': mod, 'available': False, 'version': '', 'status': type(exc).__name__ + ': ' + str(exc)[:200]})
try:
    import geotransformer
    rows.append({'module': 'geotransformer', 'available': True, 'version': '', 'status': 'OK'})
except Exception as exc:
    rows.append({'module': 'geotransformer', 'available': False, 'version': '', 'status': type(exc).__name__ + ': ' + str(exc)[:200]})
with open(os.environ['IMPORT_CSV'], 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['module','available','version','status'])
    w.writeheader(); w.writerows(rows)
ckpt = os.environ.get('GEOTRANSFORMER_CKPT')
audit = {'checkpoint_path': ckpt, 'load_ready': False, 'num_keys': '', 'top_keys': '', 'status': ''}
try:
    data = torch.load(ckpt, map_location='cpu')
    sd = data.get('state_dict', data) if isinstance(data, dict) else data
    keys = list(sd.keys()) if hasattr(sd, 'keys') else []
    audit.update({'load_ready': True, 'num_keys': len(keys), 'top_keys': ';'.join(keys[:20]), 'status': 'OK'})
except Exception as exc:
    audit.update({'status': type(exc).__name__ + ': ' + str(exc)[:500]})
with open(os.environ['CKPT_CSV'], 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=['checkpoint_path','load_ready','num_keys','top_keys','status'])
    w.writeheader(); w.writerow(audit)
""",
        encoding="utf-8",
    )
    env = {
        "GEOTRANSFORMER_ROOT": str(Path(geotransformer_root).resolve()),
        "GEOTRANSFORMER_CKPT": str(Path(checkpoint_path).resolve()),
        "IMPORT_CSV": str((output_dir / "import_check.csv").resolve()),
        "CKPT_CSV": str((output_dir / "checkpoint_load_audit.csv").resolve()),
    }
    cmd = ["conda", "run", "-n", env_name, "python", str(script)]
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=600, env={**dict(**__import__("os").environ), **env})
        report = {"returncode": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
    except Exception as exc:
        report = {"returncode": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}
    write_text(output_dir / "checkpoint_load_report.md", json.dumps(report, indent=2))
    return report
