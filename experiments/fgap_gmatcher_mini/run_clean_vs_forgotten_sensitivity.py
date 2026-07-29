import argparse
import csv
import os
import subprocess
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_gmatcher_mini.diffusion_node_forgetting import (
    apply_node_forgetting,
    audit_counterfactual_generator,
    generate_counterfactual_node_embedding,
)
from experiments.fgap_gmatcher_mini.edge_forgetting import apply_edge_forgetting
from experiments.fgap_gmatcher_mini.forgetting_probe_selector import select_edge_probe_targets, select_node_probe_targets
from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.run_gmatcher_adapter_backend_unblock import (
    ensure_dir,
    load_pair_metadata_local,
    protected_diff,
    select_case,
    write_csv,
    write_protected_diff_snapshot,
    write_text,
)
from experiments.fgap_gmatcher_mini.sensitivity_estimator import estimate_edge_sensitivity, estimate_node_sensitivity
from experiments.fgap_gmatcher_mini.teacher_student_importance import (
    IMPORTANCE_PRIOR_ABLATION_ONLY,
    audit_teacher_student_assets,
    predict_node_edge_importance,
)


PROBE_COLUMNS = [
    "pair_id",
    "probe_type",
    "probe_id",
    "graph_side",
    "importance_score",
    "selection_rank",
    "selected_by",
    "student_active",
    "teacher_active",
    "prior_status",
    "valid_for_full_method",
    "invalid_reason",
]

NODE_FORGET_COLUMNS = [
    "pair_id",
    "node_id",
    "graph_side",
    "forgetting_mode",
    "diffusion_model_used",
    "counterfactual_generator_used",
    "ablation_mask_used",
    "descriptor_norm_before",
    "descriptor_norm_after",
    "descriptor_similarity_to_original",
    "descriptor_similarity_to_replacement_source",
    "identity_shift_score",
    "valid_for_full_method",
    "invalid_reason",
]

EDGE_FORGET_COLUMNS = [
    "pair_id",
    "edge_id",
    "graph_side",
    "edge_forgetting_mode",
    "edge_removed",
    "edge_masked",
    "edge_weight_before",
    "edge_weight_after",
    "valid_edge_forgetting",
    "invalid_reason",
]

PAIR_OUTPUT_COLUMNS = [
    "pair_id",
    "solve_type",
    "probe_type",
    "probe_id",
    "graph_side",
    "protected_forward_called",
    "backend_shim_used",
    "fallback_solver_used",
    "assignment_available",
    "distribution_available",
    "distribution_source",
    "distribution_quality",
    "output_finite",
    "runtime_sec",
    "invalid_reason",
]

NODE_SENS_COLUMNS = [
    "pair_id",
    "node_id",
    "graph_side",
    "importance_prior",
    "selected_for_probe",
    "forgetting_mode",
    "distribution_source",
    "l1_shift",
    "l2_shift",
    "js_shift",
    "assignment_change_fraction",
    "matched_pair_change_count",
    "node_sensitivity",
    "protected_forward_called",
    "backend_shim_used",
    "fallback_solver_used",
    "valid_sensitivity",
    "invalid_reason",
]

EDGE_SENS_COLUMNS = [
    "pair_id",
    "edge_id",
    "graph_side",
    "importance_prior",
    "selected_for_probe",
    "forgetting_mode",
    "distribution_source",
    "l1_shift",
    "l2_shift",
    "js_shift",
    "assignment_change_fraction",
    "matched_pair_change_count",
    "edge_sensitivity",
    "protected_forward_called",
    "backend_shim_used",
    "fallback_solver_used",
    "valid_sensitivity",
    "invalid_reason",
]

SUMMARY_COLUMNS = [
    "pair_id",
    "num_node_probes",
    "num_edge_probes",
    "student_status",
    "counterfactual_status",
    "diffusion_model_used",
    "distribution_source",
    "mean_node_sensitivity",
    "max_node_sensitivity",
    "mean_edge_sensitivity",
    "max_edge_sensitivity",
    "sensitivity_valid_for_full_method",
    "invalid_reason",
]


def finite_output(out: Dict[str, object]) -> bool:
    for key in ["matching_distribution", "thr_flag"]:
        value = out.get(key)
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
                return False
    assignment = out.get("assignment")
    if assignment is not None:
        arr = np.asarray(assignment)
        if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
            return False
    return True


def solve_graph(graph, args, shim_path):
    adapter = GMatcherMiniAdapter(
        strict_method=True,
        allow_fallback=False,
        checkpoint_path=args.checkpoint_path,
        allow_cpu_scs_backend_override=True,
        require_protected_forward_call=True,
        shim_record_path=shim_path,
    )
    start = time.perf_counter()
    out = adapter.solve_full(graph)
    out["solve_runtime_sec"] = time.perf_counter() - start
    out["adapter_metadata"] = adapter.metadata_dict()
    return out


def output_row(pair_id, solve_type, probe_type, probe_id, side, out, invalid_reason=""):
    meta = out.get("adapter_metadata", {})
    return {
        "pair_id": pair_id,
        "solve_type": solve_type,
        "probe_type": probe_type,
        "probe_id": probe_id,
        "graph_side": side,
        "protected_forward_called": bool(meta.get("protected_forward_called")),
        "backend_shim_used": bool(meta.get("backend_override_used")),
        "fallback_solver_used": bool(meta.get("fallback_solver_used")),
        "assignment_available": out.get("assignment") is not None,
        "distribution_available": out.get("matching_distribution") is not None,
        "distribution_source": "hard_assignment_one_hot_proxy" if out.get("distribution_proxy_used") else "graphnet_score_map",
        "distribution_quality": "proxy_only" if out.get("distribution_proxy_used") else "relaxed_distribution",
        "output_finite": finite_output(out),
        "runtime_sec": float(out.get("solve_runtime_sec", 0.0)),
        "invalid_reason": invalid_reason,
    }


def node_side_and_local_id(global_node_id, n0):
    idx = int(global_node_id)
    if idx < n0:
        return "src", idx
    return "tgt", idx - n0


def edge_side_and_local_id(global_edge_id, num_edges0):
    idx = int(global_edge_id)
    if idx < num_edges0:
        return "src", idx
    return "tgt", idx - num_edges0


def write_teacher_student_audit(path, audit):
    lines = [
        "# Teacher / Student Importance Audit",
        "",
        f"- teacher labels found: {audit.get('teacher_labels_found')}",
        f"- teacher label count: {audit.get('teacher_count')}",
        f"- node student found: {audit.get('node_student_found')}",
        f"- edge student found: {audit.get('edge_student_found')}",
        f"- strategy student found: {audit.get('strategy_student_found')}",
        f"- student status: {audit.get('student_status')}",
        f"- safe ScanNet feature adapter exists: {audit.get('safe_feature_adapter_exists')}",
        f"- Student predictions valid on ScanNet graph features: {audit.get('student_predictions_valid_on_scannet')}",
        "",
        "## Expected Node Feature Schema",
        "",
        ", ".join(audit.get("expected_node_feature_schema", [])),
        "",
        "## ScanNet Graph Feature Schema",
        "",
        ", ".join(audit.get("scannet_graph_feature_schema", [])),
        "",
        "## Status",
        "",
        audit.get("reason", ""),
    ]
    write_text(path, "\n".join(lines) + "\n")


def update_method_fidelity_report(output_dir: str, status: str) -> None:
    path = os.path.join(output_dir, "gmatcher_fapmatcher_method_fidelity_report.md")
    if not os.path.exists(path):
        return
    text = open(path, "r", encoding="utf-8").read()
    if "## Clean-vs-Forgotten Sensitivity Update" not in text:
        text += "\n## Clean-vs-Forgotten Sensitivity Update\n\n"
    text += f"- SENSITIVITY_PIPELINE_STATUS: {status}\n"
    if status.startswith("PASS"):
        text += "- Remaining blockers: sensitivity-weighted adaptive partition not yet driven by measured sensitivity; local partition-level matching / aggregation not yet evaluated with measured partitions; ScanNet paper metrics not yet tuned or reported as main result.\n"
    else:
        text += "- Remaining blockers: Student ScanNet feature adapter / relaxed GraphNet distribution / measured partition wiring are incomplete.\n"
    write_text(path, text)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--teacher_dir", default="outputs/fgap_stage7a_llm_guided_fgap_api_budget")
    parser.add_argument("--student_dir", default="outputs/fgap_stage7b_llm_distillation/models")
    parser.add_argument("--distill_dir", default="outputs/fgap_stage7b_llm_distillation")
    parser.add_argument("--max_pairs", type=int, default=3)
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--node_probe_budget", type=int, default=4)
    parser.add_argument("--edge_probe_budget", type=int, default=4)
    parser.add_argument("--checkpoint_path", default="experiments/static/params/0001/params.pt")
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    before = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_before_sensitivity.txt"))
    if before != "CLEAN":
        print("SENSITIVITY_PIPELINE_STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2
    shim_path = os.path.join(args.output_dir, "cvxpy_scs_backend_shim_calls.csv")

    audit = audit_teacher_student_assets(args.teacher_dir, args.student_dir, args.distill_dir)
    write_teacher_student_audit(os.path.join(args.output_dir, "teacher_student_importance_audit.md"), audit)

    probe_rows: List[Dict[str, object]] = []
    node_forget_rows: List[Dict[str, object]] = []
    edge_forget_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    node_sens_rows: List[Dict[str, object]] = []
    edge_sens_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []
    all_node_sens = []
    all_edge_sens = []
    clean_ok = False
    forgotten_ok = False
    fallback_used = False
    counterfactual_ok = False
    edge_forgetting_ok = False

    metas = load_pair_metadata_local(args.pair_list, max_pairs=args.max_pairs)
    for meta in metas:
        case = select_case(meta, args.descriptor_npz_dir, args.max_keypoints)
        from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import ScanNetGraph

        graph = ScanNetGraph(
            case.keypoints0,
            case.keypoints1,
            case.descriptors0,
            case.descriptors1,
            image0=meta.image0,
            image1=meta.image1,
            K0=meta.K0,
            K1=meta.K1,
            T_0to1=meta.T_0to1,
            pair_id=case.pair_id,
        )
        clean_out = solve_graph(graph, args, shim_path)
        pair_rows.append(output_row(case.pair_id, "clean", "", "", "", clean_out))
        clean_ok = clean_ok or bool(clean_out.get("original_solver_used")) and not bool(clean_out.get("fallback_solver_used"))
        fallback_used = fallback_used or bool(clean_out.get("fallback_solver_used"))

        importance = predict_node_edge_importance(graph, audit, strict_method=True)
        node_prior = np.asarray(importance["node_importance_prior"], dtype=np.float64)
        edge_prior = np.asarray(importance["edge_importance_prior"], dtype=np.float64)
        node_sel = select_node_probe_targets(graph, node_prior, args.node_probe_budget, diversity=True)
        edge_sel = select_edge_probe_targets(graph, edge_prior, args.edge_probe_budget, diversity=True)

        for rank, gid in enumerate(node_sel["node_probe_targets"]):
            side, local_id = node_side_and_local_id(gid, len(graph.keypoints0))
            probe_rows.append(
                {
                    "pair_id": case.pair_id,
                    "probe_type": "node",
                    "probe_id": local_id,
                    "graph_side": side,
                    "importance_score": float(node_prior[int(gid)]),
                    "selection_rank": rank,
                    "selected_by": node_sel["selection_mode"],
                    "student_active": importance["student_active"],
                    "teacher_active": importance["teacher_active"],
                    "prior_status": importance["status"],
                    "valid_for_full_method": importance["valid_for_full_method"],
                    "invalid_reason": importance["invalid_reason"],
                }
            )
            desc_pool = graph.descriptors0 if side == "src" else graph.descriptors1
            emb = desc_pool[local_id]
            cf = generate_counterfactual_node_embedding(emb, {"pair_id": case.pair_id, "side": side}, desc_pool)
            forgotten_graph = apply_node_forgetting(graph, local_id, side, cf["embedding"])
            before_norm = float(np.linalg.norm(emb))
            after_norm = float(np.linalg.norm(cf["embedding"]))
            node_forget_rows.append(
                {
                    "pair_id": case.pair_id,
                    "node_id": local_id,
                    "graph_side": side,
                    "forgetting_mode": cf["status"],
                    "diffusion_model_used": cf["diffusion_model_used"],
                    "counterfactual_generator_used": cf["counterfactual_generator_used"],
                    "ablation_mask_used": False,
                    "descriptor_norm_before": before_norm,
                    "descriptor_norm_after": after_norm,
                    "descriptor_similarity_to_original": cf["similarity_to_original"],
                    "descriptor_similarity_to_replacement_source": cf["similarity_to_replacement_source"],
                    "identity_shift_score": cf["identity_shift_score"],
                    "valid_for_full_method": cf["valid_for_full_method"],
                    "invalid_reason": cf["invalid_reason"],
                }
            )
            counterfactual_ok = counterfactual_ok or bool(cf["valid_for_full_method"])
            forgotten_out = solve_graph(forgotten_graph, args, shim_path)
            forgotten_ok = forgotten_ok or bool(forgotten_out.get("original_solver_used")) and not bool(forgotten_out.get("fallback_solver_used"))
            fallback_used = fallback_used or bool(forgotten_out.get("fallback_solver_used"))
            pair_rows.append(output_row(case.pair_id, "forgotten", "node", local_id, side, forgotten_out))
            sens = estimate_node_sensitivity(clean_out, forgotten_out)
            all_node_sens.append(sens["node_sensitivity"])
            meta_out = forgotten_out.get("adapter_metadata", {})
            node_sens_rows.append(
                {
                    "pair_id": case.pair_id,
                    "node_id": local_id,
                    "graph_side": side,
                    "importance_prior": float(node_prior[int(gid)]),
                    "selected_for_probe": True,
                    "forgetting_mode": cf["status"],
                    "distribution_source": "hard_assignment_one_hot_proxy",
                    **sens,
                    "protected_forward_called": bool(meta_out.get("protected_forward_called")),
                    "backend_shim_used": bool(meta_out.get("backend_override_used")),
                    "fallback_solver_used": bool(meta_out.get("fallback_solver_used")),
                    "valid_sensitivity": np.isfinite(sens["node_sensitivity"]) and not bool(meta_out.get("fallback_solver_used")),
                    "invalid_reason": "" if np.isfinite(sens["node_sensitivity"]) else "NONFINITE_SENSITIVITY",
                }
            )

        for rank, gid in enumerate(edge_sel["edge_probe_targets"]):
            side, local_id = edge_side_and_local_id(gid, len(graph.edges0))
            prior = float(edge_prior[int(gid)]) if int(gid) < len(edge_prior) else 0.0
            probe_rows.append(
                {
                    "pair_id": case.pair_id,
                    "probe_type": "edge",
                    "probe_id": local_id,
                    "graph_side": side,
                    "importance_score": prior,
                    "selection_rank": rank,
                    "selected_by": edge_sel["selection_mode"],
                    "student_active": importance["student_active"],
                    "teacher_active": importance["teacher_active"],
                    "prior_status": importance["status"],
                    "valid_for_full_method": importance["valid_for_full_method"],
                    "invalid_reason": importance["invalid_reason"],
                }
            )
            edge_f = apply_edge_forgetting(graph, local_id, side, mode="drop_or_mask")
            edge_forget_rows.append({"pair_id": case.pair_id, **edge_f["metadata"]})
            edge_forgetting_ok = edge_forgetting_ok or bool(edge_f["metadata"]["valid_edge_forgetting"])
            forgotten_out = solve_graph(edge_f["forgotten_edge_graph"], args, shim_path)
            forgotten_ok = forgotten_ok or bool(forgotten_out.get("original_solver_used")) and not bool(forgotten_out.get("fallback_solver_used"))
            fallback_used = fallback_used or bool(forgotten_out.get("fallback_solver_used"))
            pair_rows.append(output_row(case.pair_id, "forgotten", "edge", local_id, side, forgotten_out))
            sens = estimate_edge_sensitivity(clean_out, forgotten_out)
            all_edge_sens.append(sens["edge_sensitivity"])
            meta_out = forgotten_out.get("adapter_metadata", {})
            edge_sens_rows.append(
                {
                    "pair_id": case.pair_id,
                    "edge_id": local_id,
                    "graph_side": side,
                    "importance_prior": prior,
                    "selected_for_probe": True,
                    "forgetting_mode": "drop_or_mask",
                    "distribution_source": "hard_assignment_one_hot_proxy",
                    **sens,
                    "protected_forward_called": bool(meta_out.get("protected_forward_called")),
                    "backend_shim_used": bool(meta_out.get("backend_override_used")),
                    "fallback_solver_used": bool(meta_out.get("fallback_solver_used")),
                    "valid_sensitivity": np.isfinite(sens["edge_sensitivity"]) and not bool(meta_out.get("fallback_solver_used")),
                    "invalid_reason": "" if np.isfinite(sens["edge_sensitivity"]) else "NONFINITE_SENSITIVITY",
                }
            )

        node_values = [r["node_sensitivity"] for r in node_sens_rows if r["pair_id"] == case.pair_id]
        edge_values = [r["edge_sensitivity"] for r in edge_sens_rows if r["pair_id"] == case.pair_id]
        summary_rows.append(
            {
                "pair_id": case.pair_id,
                "num_node_probes": len(node_sel["node_probe_targets"]),
                "num_edge_probes": len(edge_sel["edge_probe_targets"]),
                "student_status": audit["student_status"],
                "counterfactual_status": audit_counterfactual_generator(descriptor_pool=graph.descriptors0)["status"],
                "diffusion_model_used": False,
                "distribution_source": "hard_assignment_one_hot_proxy",
                "mean_node_sensitivity": float(np.mean(node_values)) if node_values else float("nan"),
                "max_node_sensitivity": float(np.max(node_values)) if node_values else float("nan"),
                "mean_edge_sensitivity": float(np.mean(edge_values)) if edge_values else float("nan"),
                "max_edge_sensitivity": float(np.max(edge_values)) if edge_values else float("nan"),
                "sensitivity_valid_for_full_method": False,
                "invalid_reason": "STUDENT_SCANNET_FEATURE_ADAPTER_MISSING; distribution_source=hard_assignment_one_hot_proxy",
            }
        )

    write_csv(os.path.join(args.output_dir, "probe_selection.csv"), PROBE_COLUMNS, probe_rows)
    write_csv(os.path.join(args.output_dir, "node_counterfactual_forgetting.csv"), NODE_FORGET_COLUMNS, node_forget_rows)
    write_csv(os.path.join(args.output_dir, "edge_forgetting.csv"), EDGE_FORGET_COLUMNS, edge_forget_rows)
    write_csv(os.path.join(args.output_dir, "clean_vs_forgotten_pair_outputs.csv"), PAIR_OUTPUT_COLUMNS, pair_rows)
    write_csv(os.path.join(args.output_dir, "node_sensitivity.csv"), NODE_SENS_COLUMNS, node_sens_rows)
    write_csv(os.path.join(args.output_dir, "edge_sensitivity.csv"), EDGE_SENS_COLUMNS, edge_sens_rows)
    write_csv(os.path.join(args.output_dir, "sensitivity_summary.csv"), SUMMARY_COLUMNS, summary_rows)

    after = write_protected_diff_snapshot(os.path.join(args.output_dir, "protected_source_diff_after_sensitivity.txt"))
    node_distinct = len(all_node_sens) > 0 and not np.allclose(np.asarray(all_node_sens), 0.0)
    edge_distinct = len(all_edge_sens) > 0 and not np.allclose(np.asarray(all_edge_sens), 0.0)
    sensitivity_computed = bool(node_sens_rows and edge_sens_rows)
    hard_proxy = True
    if (
        clean_ok
        and forgotten_ok
        and counterfactual_ok
        and edge_forgetting_ok
        and not fallback_used
        and sensitivity_computed
        and node_distinct
        and edge_distinct
        and after == "CLEAN"
        and audit["student_predictions_valid_on_scannet"]
        and not hard_proxy
    ):
        status = "PASS_RELAXED_DISTRIBUTION"
    elif (
        clean_ok
        and forgotten_ok
        and counterfactual_ok
        and edge_forgetting_ok
        and not fallback_used
        and sensitivity_computed
        and node_distinct
        and edge_distinct
        and after == "CLEAN"
        and audit["student_predictions_valid_on_scannet"]
    ):
        status = "PASS_HARD_ASSIGNMENT_PROXY"
    elif clean_ok and forgotten_ok and sensitivity_computed and not fallback_used and after == "CLEAN":
        status = "PARTIAL"
    else:
        status = "FAIL"

    report = [
        "# Clean-vs-Forgotten Sensitivity Report",
        "",
        f"SENSITIVITY_PIPELINE_STATUS: {status}",
        "",
        f"- Student / teacher importance active: {audit['teacher_student_active']}",
        f"- Student can be applied to ScanNet graph features: {audit['student_predictions_valid_on_scannet']}",
        f"- Importance prior status: {IMPORTANCE_PRIOR_ABLATION_ONLY}",
        "- Probe target selection: importance-guided budgeted diverse ranking",
        f"- Counterfactual node forgetting active: {counterfactual_ok}",
        "- Diffusion model used: False",
        f"- Node forgetting valid full method: {counterfactual_ok}",
        f"- Edge forgetting active: {edge_forgetting_ok}",
        f"- Clean GraphNet solve uses protected forward: {clean_ok}",
        f"- Forgotten GraphNet solves use protected forward: {forgotten_ok}",
        "- Backend shim used: True",
        f"- Fallback solver used: {fallback_used}",
        "- Distribution source: hard_assignment_one_hot_proxy",
        "- Distribution quality: proxy_only",
        f"- Sensitivity measured from clean-vs-forgotten output shift: {sensitivity_computed}",
        f"- Importance and sensitivity distinct: {node_distinct or edge_distinct}",
        f"- Node sensitivity non-constant: {node_distinct}",
        f"- Edge sensitivity non-constant: {edge_distinct}",
        f"- Protected source diff: {after}",
        "",
        "## Remaining Blockers Before Sensitivity-Weighted Partitioning",
        "",
        "- Student ScanNet feature adapter is missing; current importance prior is ablation-only.",
        "- GraphNet relaxed score map is unavailable from protected forward; sensitivity uses hard-assignment one-hot proxy.",
        "- Sensitivity-weighted partition has not yet been driven by these measured sensitivities.",
        "",
        f"- Project can proceed to partition implementation: {status in {'PASS_HARD_ASSIGNMENT_PROXY', 'PASS_RELAXED_DISTRIBUTION', 'PARTIAL'}}",
    ]
    write_text(os.path.join(args.output_dir, "clean_vs_forgotten_sensitivity_report.md"), "\n".join(report) + "\n")
    update_method_fidelity_report(args.output_dir, status)

    print(f"SENSITIVITY_PIPELINE_STATUS: {status}")
    print(f"protected source diff status: {after}")
    print(f"Student / teacher importance status: {audit['student_status']} / {audit['teacher_status']}")
    print(f"importance-vs-sensitivity separation status: {'distinct' if (node_distinct or edge_distinct) else 'not_distinct'}")
    print(f"counterfactual node forgetting status: {counterfactual_ok}")
    print("diffusion model status: unavailable")
    print(f"edge forgetting status: {edge_forgetting_ok}")
    print(f"clean GraphNet solve status: {clean_ok}")
    print(f"forgotten GraphNet solve status: {forgotten_ok}")
    print("backend shim status: used")
    print(f"fallback solver status: {fallback_used}")
    print("distribution source: hard_assignment_one_hot_proxy")
    print(f"node sensitivity valid: {bool(node_sens_rows) and node_distinct}")
    print(f"edge sensitivity valid: {bool(edge_sens_rows) and edge_distinct}")
    print(f"ready for sensitivity-weighted partitioning: {status in {'PASS_HARD_ASSIGNMENT_PROXY', 'PASS_RELAXED_DISTRIBUTION', 'PARTIAL'}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
