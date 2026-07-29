from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List

from experiments.fgap_stage37f.trackeval_install_or_import import ensure_dir, write_csv, write_text


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    ensure_dir(dst.parent)
    shutil.copyfile(src, dst)
    return True


def convert_outputs(repo_root: Path, output_dir: Path, stage38d_dir: Path) -> Dict[str, object]:
    stage = output_dir / "stage37f_b_motchallenge_format"
    stage2h = repo_root / "outputs" / "fgap_stage2h_motion_switch_control"
    methods = {
        "baseline_full_gm_adapter": stage2h / "results" / "baseline_full_gm_adapter",
        "Stage33A_FGAP": stage2h / "results" / "adaptive_k_affinity_motion_union",
        "Stage36B_38D_full_fidelity": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "full_fidelity" / "tracking_outputs",
        "confidence_top_p": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "confidence_top_p" / "tracking_outputs",
        "random_same_retained": stage38d_dir / "stage38d_b_full200_rerun" / "retained_association_outputs" / "random_same_retained" / "tracking_outputs",
    }
    gt_root = stage / "gt" / "mot_challenge" / "MOT17-train"
    tr_root = stage / "trackers" / "mot_challenge" / "MOT17-train"
    rows: List[Dict[str, object]] = []
    seqmap = stage / "seqmaps" / "MOT17-train.txt"
    ensure_dir(seqmap.parent)
    seqmap.write_text("name\n" + "\n".join(SEQUENCES) + "\n", encoding="utf-8")
    for seq in SEQUENCES:
        ok_gt = _copy(stage2h / "gt" / seq / "gt" / "gt.txt", gt_root / seq / "gt" / "gt.txt")
        (gt_root / seq / "seqinfo.ini").write_text(f"[Sequence]\nname={seq}\nseqLength=50\nimWidth=1920\nimHeight=1080\n", encoding="utf-8")
        rows.append({"method": "GT", "sequence": seq, "converted": ok_gt, "path": str((gt_root / seq / "gt" / "gt.txt").relative_to(repo_root))})
    for method, src_dir in methods.items():
        for seq in SEQUENCES:
            dst = tr_root / method / "data" / f"{seq}.txt"
            ok = _copy(src_dir / f"{seq}.txt", dst)
            rows.append({"method": method, "sequence": seq, "converted": ok, "path": str(dst.relative_to(repo_root))})
    ok_all = all(r["converted"] for r in rows)
    write_csv(stage / "motchallenge_conversion.csv", rows)
    write_text(stage / "conversion_report.md", f"MOTChallenge-format conversion success: {ok_all}\n")
    return {"converted": ok_all, "gt_folder": gt_root.parent, "trackers_folder": tr_root.parent, "seqmap": seqmap, "methods": list(methods)}
