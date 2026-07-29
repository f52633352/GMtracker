from __future__ import annotations

from pathlib import Path
from typing import Any

from mot17_calibrated_eval import evaluate_config


def run_same_retained_baselines(repo_root: Path, npy_root: Path, stage34a_dir: Path, sequences: list[str], config: dict[str, Any], reference_summary: list[dict[str, Any]], output_tracking_root: Path, prefix: str) -> dict[str, Any]:
    retained_count_by_frame = {(r["sequence"], int(r["frame"])): int(r["retained_count"]) for r in reference_summary}
    conf = evaluate_config(
        repo_root,
        npy_root,
        stage34a_dir,
        sequences,
        config,
        f"{prefix}_confidence_top_p_same_retained",
        output_tracking_root=output_tracking_root,
        mode="confidence_top_p",
        retained_count_by_frame=retained_count_by_frame,
    )
    rnd = evaluate_config(
        repo_root,
        npy_root,
        stage34a_dir,
        sequences,
        config,
        f"{prefix}_random_same_retained",
        output_tracking_root=output_tracking_root,
        mode="random_same_retained",
        retained_count_by_frame=retained_count_by_frame,
    )
    conf["overall"]["candidate_reduction"] = "same_retained"
    rnd["overall"]["candidate_reduction"] = "same_retained"
    for row in conf["sequence_rows"] + rnd["sequence_rows"]:
        row["candidate_reduction"] = "same_retained"
    return {"confidence": conf, "random": rnd}

