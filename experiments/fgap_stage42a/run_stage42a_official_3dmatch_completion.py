from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PROTECTED = ["GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"]

OFFICIAL_EXP = "experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_json(path: Path, data: object) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, object]]) -> None:
    rows = list(rows)
    ensure_dir(path.parent)
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or ["empty"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def protected_diff_status(repo_root: Path) -> str:
    proc = subprocess.run(["git", "diff", "--", *PROTECTED], cwd=str(repo_root), text=True, capture_output=True, timeout=30)
    return "CLEAN" if proc.returncode == 0 and not proc.stdout.strip() else "DIRTY"


def run_cmd(cmd: List[str], cwd: Path | None = None, timeout: int = 30) -> Dict[str, object]:
    try:
        proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout)
        return {"returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip(), "ok": proc.returncode == 0}
    except Exception as exc:
        return {"returncode": -1, "stdout": "", "stderr": repr(exc), "ok": False}


def py_torch_status(python_cmd: List[str], cwd: Path | None = None) -> Dict[str, object]:
    code = (
        "import json,os,sys,importlib.util; data={'python':sys.version.split()[0]}; "
        "spec=importlib.util.find_spec('torch'); torch=__import__('torch') if spec else None; "
        "data.update({'torch':torch.__version__,'torch_cuda_available':torch.cuda.is_available(),'torch_version_cuda':torch.version.cuda,'cuda_home':os.environ.get('CUDA_HOME')} if torch else {'error':'torch_not_importable'}); "
        "print(json.dumps(data))"
    )
    res = run_cmd([*python_cmd, "-c", code], cwd=cwd, timeout=60)
    try:
        data = json.loads(res["stdout"].splitlines()[-1]) if res["stdout"] else {}
    except Exception:
        data = {"parse_error": res}
    return data


def import_ext_status(python_cmd: List[str], geotransformer_root: Path) -> Dict[str, object]:
    code = (
        "import json,importlib.util; spec=importlib.util.find_spec('geotransformer.ext'); "
        "print(json.dumps({'import_ready': bool(spec), 'module': str(spec) if spec else None, 'error': None if spec else 'ModuleNotFound'}))"
    )
    res = run_cmd([*python_cmd, "-c", code], cwd=geotransformer_root, timeout=60)
    try:
        return json.loads(res["stdout"].splitlines()[-1]) if res["stdout"] else {"import_ready": False, "error": res["stderr"]}
    except Exception:
        return {"import_ready": False, "error": str(res)}


def conda_env_status(env_name: str, geotransformer_root: Path) -> Dict[str, object]:
    conda = run_cmd(["conda", "--version"], timeout=20)
    if not conda["ok"]:
        return {"conda_available": False, "env_name": env_name, "torch": {}, "ext": {}}
    torch = py_torch_status(["conda", "run", "-n", env_name, "python"], cwd=geotransformer_root)
    ext = import_ext_status(["conda", "run", "-n", env_name, "python"], geotransformer_root)
    return {"conda_available": True, "env_name": env_name, "torch": torch, "ext": ext}


def find_any(root: Path, patterns: List[str], limit: int = 20) -> List[str]:
    hits: List[str] = []
    for pat in patterns:
        for p in root.rglob(pat):
            hits.append(str(p))
            if len(hits) >= limit:
                return hits
    return hits


def audit_route(repo_root: Path, outputs_dir: Path, out: Path) -> Dict[str, object]:
    gt_root = repo_root / "external" / "threedmatch_baselines" / "GeoTransformer"
    exp_dir = gt_root / OFFICIAL_EXP
    ckpt = repo_root / "external" / "threedmatch_baselines" / "checkpoints" / "geotransformer" / "geotransformer-3dmatch.pth.tar"
    local_data = Path("D:/coding/C/3DMatch")
    manifest = Path("D:/coding/C/3dmatch_registration/pairs.jsonl")
    official_data_root = gt_root / "data" / "3DMatch"
    official_metadata = official_data_root / "metadata"
    test_pth = list((official_data_root / "data").glob("test/**/*.pth")) if (official_data_root / "data").exists() else []
    config = exp_dir / "config.py"
    test_py = exp_dir / "test.py"
    eval_py = exp_dir / "eval.py"
    eval_sh = exp_dir / "eval.sh"
    current_torch = py_torch_status([sys.executable], cwd=gt_root)
    current_ext = import_ext_status([sys.executable], gt_root)
    env38 = conda_env_status("geotransformer_py38", gt_root)
    envcuda = conda_env_status("geotransformer_cuda38", gt_root)
    nvcc = run_cmd(["where.exe", "nvcc"], timeout=20)
    nvidia_smi = run_cmd(["where.exe", "nvidia-smi"], timeout=20)
    label_hits = []
    for base in [outputs_dir, local_data, repo_root / "external" / "threedmatch_baselines"]:
        if base.exists():
            label_hits.extend(find_any(base, ["*overlap*", "*PIR*", "*pir*", "*superpoint*", "*patch*"], limit=50))
    official_scripts_ready = all(p.exists() for p in [config, test_py, eval_py])
    checkpoint_ready = ckpt.exists()
    dataset_local_ready = local_data.exists() and manifest.exists()
    official_dataset_ready = official_metadata.exists() and bool(test_pth)
    cuda_ready = bool(current_torch.get("torch_cuda_available")) or bool(env38.get("torch", {}).get("torch_cuda_available")) or bool(envcuda.get("torch", {}).get("torch_cuda_available"))
    ext_ready = bool(current_ext.get("import_ready")) or bool(env38.get("ext", {}).get("import_ready")) or bool(envcuda.get("ext", {}).get("import_ready"))
    exact_pir_verified = False
    blockers: List[str] = []
    if not gt_root.exists() or not official_scripts_ready:
        blockers.append("BLOCKED_MISSING_GEOTRANSFORMER_OFFICIAL_SCRIPTS")
    if not checkpoint_ready:
        blockers.append("BLOCKED_MISSING_CHECKPOINT")
    if not official_dataset_ready:
        blockers.append("BLOCKED_MISSING_OFFICIAL_3DMATCH_DATA_LAYOUT_METADATA_OR_PTH")
    if not dataset_local_ready:
        blockers.append("BLOCKED_MISSING_LOCAL_3DMATCH_DATA")
    if not cuda_ready:
        blockers.append("BLOCKED_ENVIRONMENT_TORCH_CUDA_UNAVAILABLE")
    if not nvcc["ok"]:
        blockers.append("BLOCKED_ENVIRONMENT_NVCC_UNAVAILABLE")
    if not ext_ready:
        blockers.append("BLOCKED_ENVIRONMENT_GEOTRANSFORMER_EXT_NOT_IMPORTABLE")
    if blockers:
        if any(b.startswith("BLOCKED_MISSING_CHECKPOINT") for b in blockers):
            status = "BLOCKED_MISSING_CHECKPOINT"
        elif any("DATA" in b for b in blockers):
            status = "BLOCKED_MISSING_DATA"
        elif any("ENVIRONMENT" in b for b in blockers):
            status = "BLOCKED_ENVIRONMENT"
        else:
            status = "PARTIAL_ROUTE_READY"
    else:
        status = "OFFICIAL_ROUTE_READY" if exact_pir_verified else "OFFICIAL_ROUTE_READY_NO_EXACT_PIR"
    audit = {
        "official_route_status": status,
        "paths": {
            "geotransformer_root": str(gt_root),
            "official_experiment_dir": str(exp_dir),
            "config": str(config),
            "test_py": str(test_py),
            "eval_py": str(eval_py),
            "eval_sh": str(eval_sh),
            "checkpoint": str(ckpt),
            "local_data_root": str(local_data),
            "manifest": str(manifest),
            "official_data_root": str(official_data_root),
            "official_metadata": str(official_metadata),
        },
        "exists": {
            "geotransformer_root": gt_root.exists(),
            "config": config.exists(),
            "test_py": test_py.exists(),
            "eval_py": eval_py.exists(),
            "checkpoint": checkpoint_ready,
            "local_data_root": local_data.exists(),
            "manifest": manifest.exists(),
            "official_metadata": official_metadata.exists(),
            "official_test_pth_count": len(test_pth),
        },
        "environment": {
            "current_python": current_torch,
            "current_geotransformer_ext": current_ext,
            "geotransformer_py38": env38,
            "geotransformer_cuda38": envcuda,
            "nvcc": nvcc,
            "nvidia_smi": nvidia_smi,
        },
        "exact_pir_status": "UNAVAILABLE",
        "exact_pir_note": "No verified official PIR/overlap label source was recovered. Candidate filenames are listed only for audit context and are not treated as exact PIR labels.",
        "label_candidate_hits": label_hits[:50],
        "commands_if_ready": [
            "cd external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn",
            "CUDA_VISIBLE_DEVICES=0 python test.py --snapshot=../../weights/geotransformer-3dmatch.pth.tar --benchmark=3DMatch",
            "CUDA_VISIBLE_DEVICES=0 python eval.py --benchmark=3DMatch --method=lgr",
        ],
        "blockers": blockers,
    }
    stage = out / "stage42a_a_audit"
    write_json(stage / "official_3dmatch_route_audit.json", audit)
    md = [
        "# Official 3DMatch Route Audit",
        "",
        f"- status: `{status}`",
        f"- checkpoint present: {checkpoint_ready}",
        f"- official scripts present: {official_scripts_ready}",
        f"- official dataset layout ready: {official_dataset_ready}",
        f"- local recovered data present: {dataset_local_ready}",
        f"- torch CUDA available: {cuda_ready}",
        f"- nvcc available: {nvcc['ok']}",
        f"- geotransformer.ext importable: {ext_ready}",
        f"- exact PIR status: {audit['exact_pir_status']}",
        f"- blockers: {blockers or 'none'}",
    ]
    write_text(stage / "official_3dmatch_route_audit.md", "\n".join(md) + "\n")
    return audit


def blocked_baseline(out: Path, audit: Dict[str, object]) -> Dict[str, object]:
    stage = out / "stage42a_b_baseline"
    ensure_dir(stage / "raw_logs")
    metrics: Dict[str, object] = {
        "ran": False,
        "reason": "official route not ready",
        "official_route_status": audit["official_route_status"],
        "blockers": audit["blockers"],
    }
    write_json(stage / "geotransformer_official_baseline_metrics.json", metrics)
    write_csv(stage / "geotransformer_official_baseline_metrics.csv", [metrics])
    write_text(stage / "geotransformer_official_baseline_report.md", "Official GeoTransformer baseline was not run because the route is not ready. No CPU-smoke fallback was used.\n")
    write_text(stage / "run_command.txt", "NOT_RUN: official route blocked; see stage42a_a_audit.\n")
    write_text(stage / "raw_logs" / "blocked.log", json.dumps(metrics, indent=2))
    return metrics


def blocked_fapmatcher(out: Path, audit: Dict[str, object]) -> Dict[str, object]:
    stage = out / "stage42a_c_fapmatcher"
    metrics = {
        "ran": False,
        "reason": "official GeoTransformer outputs unavailable",
        "official_route_status": audit["official_route_status"],
        "blockers": audit["blockers"],
    }
    write_json(stage / "fapmatcher_official_route_3dmatch_metrics.json", metrics)
    write_csv(stage / "fapmatcher_official_route_3dmatch_metrics.csv", [metrics])
    write_text(stage / "fapmatcher_official_route_3dmatch_report.md", "FAPMatcher official-route evaluation was not run because official GeoTransformer outputs are unavailable.\n")
    return metrics


def patch_tables(repo_root: Path, out: Path, stage29: Path, stage39a: Path, audit: Dict[str, object]) -> List[Dict[str, object]]:
    stage = out / "stage42a_d_tables"
    cpu_rows = read_csv(stage39a / "pir_proxy_summary.csv")
    rows: List[Dict[str, object]] = []
    rows.append({
        "Method": "GeoTransformer official-route baseline",
        "Route": audit["official_route_status"],
        "PIR": "NOT_RUN",
        "PIR_proxy": "NA",
        "FMR": "NA",
        "IR": "NA",
        "RR": "NA",
        "RRE": "NA",
        "RTE": "NA",
        "Candidate Reduction": "NA",
        "Runtime/FPS": "NA",
        "Status / Caveat": "official route blocked; no official metrics generated",
    })
    rows.append({
        "Method": "FAPMatcher official-route retained",
        "Route": audit["official_route_status"],
        "PIR": "NOT_RUN",
        "PIR_proxy": "NA",
        "FMR": "NA",
        "IR": "NA",
        "RR": "NA",
        "RRE": "NA",
        "RTE": "NA",
        "Candidate Reduction": "NA",
        "Runtime/FPS": "NA",
        "Status / Caveat": "official GeoTransformer outputs unavailable",
    })
    for r in cpu_rows:
        rows.append({
            "Method": r.get("method"),
            "Route": "CPU-smoke supplemental reference",
            "PIR": "UNAVAILABLE_EXACT_LABELS_NOT_FOUND",
            "PIR_proxy": r.get("PIR_proxy"),
            "FMR": r.get("FMR"),
            "IR": r.get("IR"),
            "RR": r.get("RR"),
            "RRE": r.get("RRE"),
            "RTE": r.get("RTE"),
            "Candidate Reduction": r.get("candidate_reduction"),
            "Runtime/FPS": "NOT_RECORDED",
            "Status / Caveat": "CPU-smoke only; not official 3DMatch/GeoTransformer",
        })
    write_csv(stage / "final_3dmatch_stage42a_official_route_table.csv", rows)
    cols = ["Method", "Route", "PIR", "PIR_proxy", "FMR", "IR", "RR", "RRE", "RTE", "Candidate Reduction", "Runtime/FPS", "Status / Caveat"]
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    table = "\n".join(lines) + "\n"
    write_text(stage / "final_3dmatch_stage42a_official_route_table.md", table)
    write_text(stage / "final_3dmatch_stage42a_paper_safe_table.md", "3DMatch official route was not completed. CPU-smoke rows are supplemental only.\n\n" + table)
    return rows


def write_claims(out: Path, audit: Dict[str, object]) -> Dict[str, object]:
    stage = out / "stage42a_e_claims"
    completed = audit["official_route_status"] in {"OFFICIAL_ROUTE_READY", "OFFICIAL_ROUTE_READY_NO_EXACT_PIR"}
    claims = {
        "official_3dmatch_route_completed": False,
        "exact_pir_recovered": audit["exact_pir_status"] != "UNAVAILABLE",
        "cpu_smoke_should_move_to_supplemental": True,
        "can_claim": [
            "3DMatch CPU-smoke retained-ID evaluation remains supplemental.",
            "Official route is audited with precise blockers.",
        ],
        "cannot_claim": [
            "official 3DMatch benchmark",
            "official GeoTransformer reproduction",
            "exact PIR",
            "paper Table XII equivalence",
        ],
        "recommended_final_placement": "Move CPU-smoke 3DMatch to supplemental or caveated supporting evidence unless official CUDA/dataset/PIR route is completed.",
        "blockers": audit["blockers"],
    }
    write_json(stage / "claim_status.json", claims)
    write_text(
        stage / "paper_safe_3dmatch_claims.md",
        "# Paper-Safe 3DMatch Claims\n\n"
        f"- official route completed: {completed and not audit['blockers']}\n"
        f"- exact PIR recovered: {claims['exact_pir_recovered']}\n"
        "- CPU-smoke results must remain supplemental/caveated.\n"
        "- Do not compare CPU-smoke values to Table XII as equivalent.\n"
        f"- blockers: {audit['blockers'] or 'none'}\n",
    )
    return claims


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", required=True)
    p.add_argument("--outputs_dir", required=True)
    p.add_argument("--stage29_dir", required=True)
    p.add_argument("--stage39a_dir", required=True)
    p.add_argument("--stage41a_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--audit_official_route", action="store_true")
    p.add_argument("--run_baseline_if_ready", action="store_true")
    p.add_argument("--apply_fapmatcher_if_outputs_available", action="store_true")
    p.add_argument("--patch_tables", action="store_true")
    p.add_argument("--write_claims", action="store_true")
    p.add_argument("--strict_no_fabrication", action="store_true")
    p.add_argument("--strict_no_cpu_smoke_as_official", action="store_true")
    p.add_argument("--strict_no_pir_proxy_as_exact_pir", action="store_true")
    p.add_argument("--strict_conservative_claims", action="store_true")
    args = p.parse_args()
    repo_root = Path(args.repo_root).resolve()
    out = (repo_root / args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    protected = protected_diff_status(repo_root)
    audit = audit_route(repo_root, repo_root / args.outputs_dir, out) if args.audit_official_route else {"official_route_status": "BLOCKED_UNKNOWN", "blockers": ["AUDIT_NOT_RUN"], "exact_pir_status": "UNAVAILABLE"}
    official_ready = audit["official_route_status"] in {"OFFICIAL_ROUTE_READY", "OFFICIAL_ROUTE_READY_NO_EXACT_PIR"}
    commands_run: List[str] = []
    baseline = blocked_baseline(out, audit)
    fap = blocked_fapmatcher(out, audit)
    tables = patch_tables(repo_root, out, repo_root / args.stage29_dir, repo_root / args.stage39a_dir, audit) if args.patch_tables else []
    claims = write_claims(out, audit) if args.write_claims else {}
    table_paths = [
        str(out / "stage42a_d_tables" / "final_3dmatch_stage42a_official_route_table.md"),
        str(out / "stage42a_d_tables" / "final_3dmatch_stage42a_official_route_table.csv"),
        str(out / "stage42a_d_tables" / "final_3dmatch_stage42a_paper_safe_table.md"),
    ]
    dashboard = {
        "protected_source_diff_status": protected,
        "official_route_status": audit["official_route_status"],
        "cuda_status": audit["environment"],
        "dataset_status": audit["exists"],
        "checkpoint_status": audit["exists"].get("checkpoint"),
        "exact_pir_status": audit["exact_pir_status"],
        "baseline_metrics_available": False,
        "fapmatcher_metrics_available": False,
        "candidate_reduction_available": False,
        "cpu_smoke_retained_as_supplemental": True,
        "blockers": audit["blockers"],
        "commands_run": commands_run,
        "output_tables": table_paths,
        "recommended_next_action": "Do not use current 3DMatch as official. To complete official route, prepare official GeoTransformer CUDA/native extension environment, official 3DMatch data layout, and exact PIR/overlap labels if Table XII PIR is required.",
    }
    write_json(out / "stage42a_dashboard.json", dashboard)
    write_text(out / "stage42a_report.md", json.dumps(dashboard, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
