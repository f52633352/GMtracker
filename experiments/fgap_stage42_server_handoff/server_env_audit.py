from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def default_layout() -> Dict[str, str]:
    user = os.environ.get("USER") or os.environ.get("USERNAME") or "USER"
    remote_root = os.environ.get("REMOTE_ROOT", f"/scratch/{user}/fapmatcher_3dmatch")
    gmtracker_root = os.environ.get("GMTRACKER_ROOT", f"{remote_root}/GMTracker")
    geotransformer_root = os.environ.get("GEOTRANSFORMER_ROOT", f"{remote_root}/external/GeoTransformer")
    output_root = os.environ.get("OUTPUT_ROOT", f"{gmtracker_root}/outputs/fgap_stage42b_linux_geotransformer_runtime_restore")
    return {
        "REMOTE_ROOT": remote_root,
        "GMTRACKER_ROOT": gmtracker_root,
        "GEOTRANSFORMER_ROOT": geotransformer_root,
        "THREEDMATCH_ROOT": os.environ.get("THREEDMATCH_ROOT", f"{geotransformer_root}/data/3DMatch"),
        "OUTPUT_ROOT": output_root,
        "CONDA_ENV_NAME": os.environ.get("CONDA_ENV_NAME", "geotransformer38"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }


def run(cmd: List[str], cwd: Path | None = None, timeout: int = 60) -> Dict[str, object]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout)
        return {"cmd": cmd, "returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip(), "ok": proc.returncode == 0}
    except Exception as exc:
        return {"cmd": cmd, "returncode": -1, "stdout": "", "stderr": repr(exc), "ok": False}


def python_probe() -> Dict[str, object]:
    code = (
        "import json, os, sys, importlib.util; "
        "data={'python':sys.version.split()[0], 'executable':sys.executable}; "
        "spec=importlib.util.find_spec('torch'); "
        "torch=__import__('torch') if spec else None; "
        "data.update({'torch':torch.__version__, 'torch_cuda_available':torch.cuda.is_available(), 'torch_version_cuda':torch.version.cuda, 'cuda_home':os.environ.get('CUDA_HOME')} if torch else {'torch_error':'torch_not_importable'}); "
        "print(json.dumps(data))"
    )
    res = run([sys.executable, "-c", code])
    try:
        return json.loads(res["stdout"].splitlines()[-1]) if res["stdout"] else {"error": res}
    except Exception:
        return {"parse_error": res}


def geotransformer_ext_probe(geotransformer_root: Path) -> Dict[str, object]:
    code = (
        "import json, importlib.util; "
        "spec=importlib.util.find_spec('geotransformer.ext'); "
        "print(json.dumps({'import_ready': bool(spec), 'module': str(spec) if spec else None}))"
    )
    res = run([sys.executable, "-c", code], cwd=geotransformer_root if geotransformer_root.exists() else None)
    try:
        return json.loads(res["stdout"].splitlines()[-1]) if res["stdout"] else {"import_ready": False, "error": res["stderr"]}
    except Exception:
        return {"import_ready": False, "error": res}


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_md(path: Path, audit: Dict[str, object]) -> None:
    lines = [
        "# Stage42 Server Environment Audit",
        "",
        f"- python: `{audit['python'].get('python', 'UNKNOWN')}`",
        f"- torch: `{audit['python'].get('torch', 'NOT_IMPORTABLE')}`",
        f"- torch CUDA available: `{audit['python'].get('torch_cuda_available', False)}`",
        f"- torch CUDA version: `{audit['python'].get('torch_version_cuda', None)}`",
        f"- nvcc found: `{audit['tools']['nvcc']}`",
        f"- nvidia-smi found: `{audit['tools']['nvidia_smi']}`",
        f"- conda found: `{audit['tools']['conda']}`",
        f"- geotransformer.ext importable: `{audit['geotransformer_ext'].get('import_ready', False)}`",
        f"- status: `{audit['status']}`",
        "",
        "## Blockers",
    ]
    lines.extend(f"- `{b}`" for b in audit["blockers"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_environment(output_root: Path, geotransformer_root: Path) -> Dict[str, object]:
    py = python_probe()
    tools = {
        "conda": shutil.which("conda") is not None,
        "nvcc": shutil.which("nvcc") is not None,
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
    }
    ext = geotransformer_ext_probe(geotransformer_root)
    blockers: List[str] = []
    if not py.get("torch_cuda_available"):
        blockers.append("BLOCKED_TORCH_CUDA_UNAVAILABLE")
    if not tools["nvcc"]:
        blockers.append("BLOCKED_NVCC_NOT_FOUND")
    if not ext.get("import_ready"):
        blockers.append("BLOCKED_GEOTRANSFORMER_EXT_NOT_IMPORTABLE")
    audit = {
        "layout": default_layout(),
        "python": py,
        "tools": tools,
        "geotransformer_ext": ext,
        "blockers": blockers,
        "status": "ENV_READY" if not blockers else "ENV_BLOCKED",
    }
    stage = output_root / "server_env_audit"
    write_json(stage / "server_env_audit.json", audit)
    write_md(stage / "server_env_audit.md", audit)
    return audit


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_root", default=default_layout()["OUTPUT_ROOT"])
    parser.add_argument("--geotransformer_root", default=default_layout()["GEOTRANSFORMER_ROOT"])
    args = parser.parse_args()
    audit = audit_environment(Path(args.output_root), Path(args.geotransformer_root))
    print(json.dumps({"status": audit["status"], "blockers": audit["blockers"]}, indent=2))
    return 0 if audit["status"] == "ENV_READY" else 2


if __name__ == "__main__":
    raise SystemExit(main())

