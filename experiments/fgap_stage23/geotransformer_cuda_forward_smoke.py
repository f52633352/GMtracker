from __future__ import annotations

import csv
import json
import pickle
import subprocess
from pathlib import Path
from typing import Dict, List


def load_packed_items(packed_data_dir: Path, max_pairs: int) -> List[Path]:
    files = sorted(packed_data_dir.glob("*.pth"))
    return files[:max_pairs]


def run_forward_smoke(
    repo_root: Path,
    geotransformer_root: Path,
    checkpoint: Path,
    packed_data_dir: Path,
    env_name: str,
    ext_ready: bool,
    max_pairs: int,
    output_dir: Path,
) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "cuda_forward_pair_outputs.csv"
    key_audit = output_dir / "cuda_forward_output_key_audit.json"
    if not ext_ready:
        write_empty_forward(output_csv, key_audit, "geotransformer.ext is not import-ready")
        write_report(output_dir, False, 0, ["OFFICIAL_EXT_NOT_READY"])
        return {"forward_smoke_run": False, "forward_success_count": 0, "outputs_pickle": "", "blockers": ["OFFICIAL_EXT_NOT_READY"]}

    packed_files = load_packed_items(packed_data_dir, max_pairs)
    temp_script = output_dir / "_run_cuda_forward.py"
    outputs_pickle = output_dir / "cuda_forward_outputs.pkl"
    temp_script.write_text(
        build_forward_script(repo_root, geotransformer_root, checkpoint, packed_files, max_pairs, outputs_pickle),
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["conda", "run", "-n", env_name, "python", str(temp_script)],
        cwd=str(repo_root),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=1800,
        check=False,
    )
    (output_dir / "cuda_forward_stdout_stderr.txt").write_text(
        "STDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr + "\n",
        encoding="utf-8",
    )
    if proc.returncode != 0 or not outputs_pickle.exists():
        write_empty_forward(output_csv, key_audit, proc.stderr[-2000:])
        write_report(output_dir, False, 0, ["BLOCKED_RUNTIME_ERROR"])
        return {"forward_smoke_run": True, "forward_success_count": 0, "outputs_pickle": "", "blockers": ["BLOCKED_RUNTIME_ERROR"]}

    with outputs_pickle.open("rb") as f:
        payload = pickle.load(f)
    rows = payload.get("rows", [])
    outputs = payload.get("outputs", [])
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["pair_id", "forward_success", "output_keys", "num_corr", "runtime_sec", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    output_keys = sorted({key for out in outputs for key in out.keys()})
    key_audit.write_text(json.dumps({"output_keys": output_keys, "model_info": payload.get("model_info", {})}, indent=2), encoding="utf-8")
    success_count = sum(1 for row in rows if row.get("forward_success"))
    write_report(output_dir, True, success_count, [])
    return {"forward_smoke_run": True, "forward_success_count": success_count, "outputs_pickle": str(outputs_pickle), "blockers": []}


def build_forward_script(
    repo_root: Path,
    geotransformer_root: Path,
    checkpoint: Path,
    packed_files: List[Path],
    max_pairs: int,
    outputs_pickle: Path,
) -> str:
    file_list = ",\n".join([f"r'{str(path)}'" for path in packed_files])
    return f"""
import importlib.util
from pathlib import Path
import pickle
import sys
import torch

repo_root = Path(r'{repo_root}')
sys.path.insert(0, str(repo_root))
runner_path = repo_root / 'experiments' / 'fgap_stage20' / 'geotransformer_smoke_runner.py'
spec = importlib.util.spec_from_file_location('stage23_gt_smoke_runner', runner_path)
module = importlib.util.module_from_spec(spec)
sys.modules['stage23_gt_smoke_runner'] = module
spec.loader.exec_module(module)
run_forward_smoke = module.run_forward_smoke

items = []
for path in [{file_list}]:
    item = torch.load(path, map_location='cpu')
    if 'pair_id' not in item:
        item['pair_id'] = Path(path).stem
    items.append(item)

rows, outputs, model_info = run_forward_smoke(
    Path(r'{geotransformer_root}'),
    Path(r'{checkpoint}'),
    items,
    {max_pairs},
)
with open(r'{outputs_pickle}', 'wb') as f:
    pickle.dump({{'rows': rows, 'outputs': outputs, 'model_info': model_info}}, f)
"""


def write_empty_forward(output_csv: Path, key_audit: Path, reason: str) -> None:
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "forward_success", "output_keys", "num_corr", "runtime_sec", "error"])
        writer.writeheader()
        writer.writerow({"pair_id": "", "forward_success": False, "output_keys": "", "num_corr": 0, "runtime_sec": "", "error": reason})
    key_audit.write_text(json.dumps({"output_keys": [], "error": reason}, indent=2), encoding="utf-8")


def write_report(output_dir: Path, ran: bool, success_count: int, blockers: List[str]) -> None:
    report = [
        "# Stage 23 Official Extension Forward Smoke",
        "",
        f"- Forward smoke run: `{ran}`",
        f"- Forward success count: `{success_count}`",
        f"- Blockers: `{', '.join(blockers) or 'none'}`",
    ]
    (output_dir / "cuda_forward_smoke_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
