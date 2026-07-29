from typing import Dict, Iterable, List

import numpy as np

from experiments.fgap_stage11.fapmatcher_sg_eval import metric_for_assignment, summarize
from experiments.fgap_stage11.fapmatcher_sg_partition import local_match_and_aggregate
from experiments.fgap_stage11.fapmatcher_sg_sanity_baselines import prune_assignment
from experiments.fgap_stage11.fapmatcher_sg_sensitivity import measure_sensitivity, recompute_scores, row_distribution
from experiments.fgap_stage11.superglue_candidate_graph import build_candidate_graph, to_student_graph


def _uniform_student_model_like():
    return {"coef": [1.0, 0.0, 0.0, 0.0]}


def run_ablation(args, ids: Iterable[str], cfg: Dict[str, object], student_model, diffusion_bundle, convention, meta_by_pair, ablation: str):
    rows = []
    for pid in ids:
        cg = build_candidate_graph(pid, args.descriptor_npz_dir, args.superglue_npz_dir, cfg["graph_type"], int(cfg["expansion_k"]), max_keypoints=256)
        sg = to_student_graph(cg)
        if ablation == "w/o LLM/Student importance":
            sens = measure_sensitivity(cg, sg, _uniform_student_model_like(), diffusion_bundle, node_budget=8, edge_budget=8)
            out = local_match_and_aggregate(cg, sens, cfg)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        elif ablation == "w/o measured sensitivity":
            assignment = prune_assignment(cg, "confidence_top_p", len(cg.candidates))
            cand_red = float(1.0 - len(assignment) / max(1, len(cg.keypoints0) * len(cg.keypoints1)))
        elif ablation == "w/o sensitivity partition":
            assignment = prune_assignment(cg, "confidence_top_p", len(cg.candidates))
            cand_red = float(1.0 - len(assignment) / max(1, len(cg.keypoints0) * len(cg.keypoints1)))
        elif ablation == "random partition same budget":
            assignment = prune_assignment(cg, "random", len(cg.candidates), seed=11)
            cand_red = float(1.0 - len(assignment) / max(1, len(cg.keypoints0) * len(cg.keypoints1)))
        elif ablation == "w/o patch correction":
            mod = dict(cfg, patch_protect_weight=0.0, overlap_penalty=0.0)
            sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
            out = local_match_and_aggregate(cg, sens, mod)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        elif ablation == "w/o overlap penalty only":
            mod = dict(cfg, overlap_penalty=0.0)
            sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
            out = local_match_and_aggregate(cg, sens, mod)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        elif ablation == "w/o patch protection only":
            mod = dict(cfg, patch_protect_weight=0.0)
            sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
            out = local_match_and_aggregate(cg, sens, mod)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        elif ablation == "w/o diffusion forgetting":
            # Strictly no node forgetting: use clean distribution and confidence assignment.
            assignment = prune_assignment(cg, "confidence_top_p", len(cg.candidates))
            cand_red = float(1.0 - len(assignment) / max(1, len(cg.keypoints0) * len(cg.keypoints1)))
        elif ablation == "w/o edge forgetting":
            sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=0)
            out = local_match_and_aggregate(cg, sens, cfg)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        else:
            sens = measure_sensitivity(cg, sg, student_model, diffusion_bundle, node_budget=8, edge_budget=8)
            out = local_match_and_aggregate(cg, sens, cfg)
            assignment = out["assignment"]
            cand_red = out["candidate_reduction"]
        metric = metric_for_assignment(cg, assignment, meta_by_pair[pid], args.image_root, args.superglue_root, convention)
        rows.append(
            {
                "pair_id": pid,
                "method": ablation,
                "num_matches": metric["num_matches"],
                "num_inliers": metric["num_inliers"],
                "precision": metric["precision"],
                "matching_score": metric["matching_score"],
                "pose_error_R": metric["pose_error_R"],
                "pose_error_t": metric["pose_error_t"],
                "pose_error_max": metric["pose_error_max"],
                "metric_status": metric["metric_status"],
                "Cand.Red.": cand_red,
            }
        )
    summary = summarize(rows, args.superglue_root)
    summary["method"] = ablation
    summary["Cand.Red."] = float(np.mean([r["Cand.Red."] for r in rows])) if rows else 0.0
    return rows, summary
