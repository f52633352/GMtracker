from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict

from experiments.fgap_stage30.final_experiment_ledger import write_csv


def rerun_3dmatch_locked(repo_root: Path, output_dir: Path) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the nested Stage 29 artifact path short enough for Windows while
    # copying the required Stage 32 summary artifacts back into output_dir.
    stage29_equiv = repo_root / "outputs" / "_stage32_3dm_locked_tmp"
    python_cmd = ["conda", "run", "-n", "geotransformer_py38", "python"] if shutil.which("conda") else [sys.executable]
    cmd = python_cmd + [
        "experiments/fgap_stage29/run_stage29_all80_cpu_smoke_locked_eval.py",
        "--repo_root",
        ".",
        "--stage20f_dir",
        "outputs/fgap_stage20f_geotransformer_ext_resolution",
        "--stage24_dir",
        "outputs/fgap_stage24_3dmatch_llm_student_cpu_smoke",
        "--stage27_dir",
        "outputs/fgap_stage27_rawcorr_fresh_metric_recompute",
        "--stage28_dir",
        "outputs/fgap_stage28_expand_20pair_cpu_smoke",
        "--packed_data_dir",
        "outputs/fgap_stage20d_geotransformer_pack_smoke/stage20d_c_packed_data",
        "--threedmatch_manifest",
        "D:/coding/C/3dmatch_registration/pairs.jsonl",
        "--threedmatch_data_root",
        "D:/coding/C/3DMatch",
        "--select_all_recovered_pairs",
        "--prepare_packed_data",
        "--rerun_cpu_forward_with_raw_serialization",
        "--create_real_stable_ids",
        "--run_locked_fapmatcher_variants",
        "--fresh_recompute_metrics",
        "--compare_scale_results",
        "--classify_claims",
        "--max_pairs",
        "80",
        "--reuse_stage24_llm_labels",
        "--reuse_stage24_student",
        "--no_llm_api",
        "--skip_cuda",
        "--skip_scannet",
        "--skip_mot17",
        "--strict_no_fallback",
        "--output_dir",
        str(stage29_equiv),
    ]
    proc = subprocess.run(cmd, cwd=str(repo_root), text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    (output_dir / "threedmatch_rerun_report.md").write_text(
        "# 3DMatch Locked Rerun\n\n"
        f"- Command return code: `{proc.returncode}`\n"
        "- Status label: `THREEDMATCH_GEOTRANSFORMER_CPU_SMOKE`\n"
        "- CUDA skipped; LLM API disabled.\n\n"
        "## Command Output Tail\n\n```text\n"
        + proc.stdout[-4000:]
        + "\n```\n",
        encoding="utf-8",
    )
    summary_src = stage29_equiv / "stage29e_variant_eval" / "variant_summary_metrics.csv"
    pair_src = stage29_equiv / "stage29e_variant_eval" / "variant_pair_metrics.csv"
    if summary_src.exists():
        shutil.copyfile(summary_src, output_dir / "threedmatch_rerun_summary.csv")
    else:
        write_csv(output_dir / "threedmatch_rerun_summary.csv", [{"status": "THREEDMATCH_RERUN_FAILED", "returncode": proc.returncode}])
    if pair_src.exists():
        shutil.copyfile(pair_src, output_dir / "threedmatch_rerun_pair_metrics.csv")
    else:
        write_csv(output_dir / "threedmatch_rerun_pair_metrics.csv", [{"status": "THREEDMATCH_RERUN_FAILED", "returncode": proc.returncode}])
    return {
        "status": "THREEDMATCH_RERUN_SUCCESS" if proc.returncode == 0 and summary_src.exists() else "THREEDMATCH_RERUN_FAILED",
        "returncode": proc.returncode,
        "summary": str(output_dir / "threedmatch_rerun_summary.csv"),
    }
