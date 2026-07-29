import importlib.util
import json
import os
import re
import subprocess
import sys
from typing import Dict, Iterable, List, Tuple

from experiments.fgap_stage15.scannet_baseline_smoke import ensure_dir, write_csv, write_json, write_text


TARGET_IMPORTS = ["einops", "yacs", "kornia", "pytorch_lightning"]
BASE_IMPORTS = ["torch", "cv2", "numpy"]


def _read(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def resolve_dependency_versions(scannet_baseline_root: str, output_dir: str) -> Dict[str, object]:
    files = [
        os.path.join(scannet_baseline_root, "LoFTR", "requirements.txt"),
        os.path.join(scannet_baseline_root, "LoFTR", "environment.yaml"),
        os.path.join(scannet_baseline_root, "LoFTR", "README.md"),
        os.path.join(scannet_baseline_root, "QuadTreeAttention", "FeatureMatching", "requirements.txt"),
        os.path.join(scannet_baseline_root, "QuadTreeAttention", "FeatureMatching", "environment.yaml"),
        os.path.join(scannet_baseline_root, "QuadTreeAttention", "FeatureMatching", "README.md"),
    ]
    text = "\n".join(_read(p) for p in files)
    plan: Dict[str, str] = {}
    patterns = {
        "einops": r"einops\s*([<>=!~]+[^\s#]+)?",
        "yacs": r"yacs\s*([<>=!~]+[^\s#]+)?",
        "kornia": r"kornia\s*([<>=!~]+[^\s#]+)?",
        "pytorch-lightning": r"pytorch-lightning\s*([<>=!~]+[^\s#]+)?",
    }
    for pkg, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match and match.group(1):
            plan[pkg] = f"{pkg}{match.group(1)}"
        elif pkg == "yacs":
            plan[pkg] = "yacs>=0.1.8"
        else:
            plan[pkg] = pkg
    install_cmd = [sys.executable, "-m", "pip", "install", plan["einops"], plan["yacs"], plan["kornia"], plan["pytorch-lightning"]]
    obj = {
        "source_files": [p for p in files if os.path.exists(p)],
        "resolved_packages": plan,
        "install_command": install_cmd,
        "notes": "Versions are taken from LoFTR/QuadTree FeatureMatching requirements where present.",
    }
    stage = os.path.join(output_dir, "stage15c_a_dependency_resolution")
    write_json(os.path.join(stage, "dependency_resolution.json"), obj)
    write_text(os.path.join(stage, "planned_install_commands.txt"), " ".join(install_cmd) + "\n")
    lines = ["# Stage 15C Dependency Resolution", ""]
    for pkg, spec in plan.items():
        lines.append(f"- {pkg}: `{spec}`")
    lines.extend(["", "Install command:", "", "```powershell", " ".join(install_cmd), "```", ""])
    write_text(os.path.join(stage, "dependency_resolution.md"), "\n".join(lines))
    return obj


def install_missing_dependencies(resolution: Dict[str, object], output_dir: str, do_install: bool) -> Dict[str, object]:
    stage = os.path.join(output_dir, "stage15c_b_import_check")
    ensure_dir(stage)
    cmd = list(resolution.get("install_command", []))
    already_missing = missing_imports(TARGET_IMPORTS)
    if not do_install or not already_missing:
        log = "Install skipped.\n" if not do_install else "No target imports missing before install.\n"
        write_text(os.path.join(stage, "install_log.txt"), log)
        return {"install_attempted": False, "install_success": not already_missing, "returncode": 0, "missing_before": already_missing}
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
    log = proc.stdout
    compatible_override_used = False
    override_cmd: List[str] = []
    if proc.returncode != 0 and "PyYAML" in proc.stdout and "cython_sources" in proc.stdout:
        # The cloned repositories pin pytorch-lightning==1.3.5 for Python 3.8.
        # On the current Python 3.13 environment, its PyYAML<=5.4.1 dependency has
        # no usable wheel and fails during source-build metadata generation. Retry
        # only the approved package set with an environment-compatible Lightning.
        compatible_override_used = True
        override_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "einops==0.3.0",
            "yacs>=0.1.8",
            "kornia==0.4.1",
            "pytorch-lightning",
        ]
        proc2 = subprocess.run(override_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        log += "\n\n===== COMPATIBILITY OVERRIDE RETRY =====\n" + proc2.stdout
        proc = proc2
    write_text(os.path.join(stage, "install_log.txt"), log)
    return {
        "install_attempted": True,
        "install_success": proc.returncode == 0,
        "returncode": proc.returncode,
        "missing_before": already_missing,
        "command": " ".join(cmd),
        "compatible_override_used": compatible_override_used,
        "compatible_override_command": " ".join(override_cmd),
    }


def missing_imports(names: Iterable[str]) -> List[str]:
    return [name for name in names if importlib.util.find_spec(name) is None]


def run_import_checks(output_dir: str) -> Tuple[bool, List[Dict[str, object]]]:
    rows: List[Dict[str, object]] = []
    for name in [*TARGET_IMPORTS, *BASE_IMPORTS]:
        try:
            mod = __import__(name)
            version = getattr(mod, "__version__", "")
            ok = True
            err = ""
        except Exception as exc:
            version = ""
            ok = False
            err = repr(exc)
        rows.append({"import_name": name, "import_ok": ok, "version": version, "error": err})
    stage = os.path.join(output_dir, "stage15c_b_import_check")
    write_csv(os.path.join(stage, "import_check.csv"), rows)
    ok_all = all(bool(r["import_ok"]) for r in rows)
    lines = ["# Stage 15C Import Check", "", f"- import_check_pass: `{ok_all}`", ""]
    for row in rows:
        lines.append(f"- {row['import_name']}: `{row['import_ok']}` {row.get('version') or row.get('error')}")
    write_text(os.path.join(stage, "import_check_report.md"), "\n".join(lines))
    return ok_all, rows
