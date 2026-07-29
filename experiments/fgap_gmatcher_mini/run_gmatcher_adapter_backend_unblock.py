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

from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.local_subgraph_matching import extract_local_subgraph, run_all_local_subgraphs


BACKEND_COLUMNS = [
    "pair_id",
    "graph_num_nodes0",
    "graph_num_nodes1",
    "graph_num_edges0",
    "graph_num_edges1",
    "protected_forward_called",
    "external_faithful_wrapper_used",
    "original_solver_used",
    "fallback_solver_used",
    "solver_backend_requested",
    "solver_backend_actual",
    "backend_override_used",
    "faithful_backend_substitution",
    "full_solve_success",
    "local_solve_success",
    "assignment_available",
    "score_map_available",
    "distribution_available",
    "distribution_proxy_used",
    "output_finite",
    "exception_type",
    "exception_message",
    "runtime_sec",
    "valid_backend_unblock_result",
    "invalid_reason",
]

LOCAL_COLUMNS = [
    "pair_id",
    "subgraph_id",
    "subgraph_num_nodes0",
    "subgraph_num_nodes1",
    "protected_forward_called",
    "external_faithful_wrapper_used",
    "original_solver_used",
    "fallback_solver_used",
    "solver_backend_requested",
    "solver_backend_actual",
    "backend_override_used",
    "local_solve_success",
    "local_assignment_available",
    "local_score_map_available",
    "local_distribution_available",
    "local_output_finite",
    "valid_local_backend_result",
    "invalid_reason",
]


class PairMeta:
    def __init__(self, image0, image1, K0, K1, T_0to1):
        self.image0 = image0
        self.image1 = image1
        self.K0 = K0
        self.K1 = K1
        self.T_0to1 = T_0to1


class DescriptorCase:
    pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, columns, rows) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def protected_diff() -> str:
    result = subprocess.run(
        ["git", "diff", "--", "GMMOT/gmatching.py", "GMMOT/assignment.py", "utils/tracker.py", "gmtracker_app.py"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def write_protected_diff_snapshot(path: str) -> str:
    diff = protected_diff()
    write_text(path, diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    return "DIRTY" if diff else "CLEAN"


def pair_id_from_names(image0, image1):
    return f"{image0.rsplit('.', 1)[0]}_{image1.rsplit('.', 1)[0]}_matches"


def load_pair_metadata_local(path, max_pairs):
    metas = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.strip().split()
            vals = [float(x) for x in parts[4:]]
            metas.append(
                PairMeta(
                    parts[0],
                    parts[1],
                    np.asarray(vals[0:9], dtype=np.float64).reshape(3, 3),
                    np.asarray(vals[9:18], dtype=np.float64).reshape(3, 3),
                    np.asarray(vals[18:34], dtype=np.float64).reshape(4, 4),
                )
            )
            if len(metas) >= int(max_pairs):
                break
    return metas


def _safe_l2(x):
    arr = np.asarray(x, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def select_indices(scores, max_keypoints):
    n = len(scores)
    if n <= int(max_keypoints):
        return np.arange(n, dtype=np.int64)
    return np.sort(np.argsort(-np.asarray(scores), kind="mergesort")[: int(max_keypoints)]).astype(np.int64)


def select_case(meta, descriptor_dir, max_keypoints):
    pair_id = pair_id_from_names(meta.image0, meta.image1)
    path = os.path.join(descriptor_dir, f"{pair_id}.npz")
    data = np.load(path, allow_pickle=False)
    case = DescriptorCase()
    k0 = np.asarray(data["keypoints0"], dtype=np.float32)
    k1 = np.asarray(data["keypoints1"], dtype=np.float32)
    d0 = np.asarray(data["descriptors0"], dtype=np.float32)
    d1 = np.asarray(data["descriptors1"], dtype=np.float32)
    if d0.shape[0] != k0.shape[0] and d0.shape[1] == k0.shape[0]:
        d0 = d0.T
    if d1.shape[0] != k1.shape[0] and d1.shape[1] == k1.shape[0]:
        d1 = d1.T
    s0 = np.asarray(data["scores0"], dtype=np.float32) if "scores0" in data else np.ones((len(k0),), dtype=np.float32)
    s1 = np.asarray(data["scores1"], dtype=np.float32) if "scores1" in data else np.ones((len(k1),), dtype=np.float32)
    idx0 = select_indices(s0, max_keypoints)
    idx1 = select_indices(s1, max_keypoints)
    case.pair_id = pair_id
    case.keypoints0 = k0[idx0]
    case.keypoints1 = k1[idx1]
    case.descriptors0 = _safe_l2(d0[idx0])
    case.descriptors1 = _safe_l2(d1[idx1])
    return case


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


def backend_row(pair_id, graph, adapter, full_out, local_success, start, exc_type="", exc_msg=""):
    meta = adapter.metadata
    assignment_available = bool(full_out and full_out.get("assignment") is not None)
    distribution_available = bool(full_out and full_out.get("matching_distribution") is not None)
    score_map_available = bool(full_out and full_out.get("score_map") is not None)
    output_finite = finite_output(full_out) if full_out else False
    full_success = bool(full_out and full_out.get("original_solver_used") and not full_out.get("fallback_solver_used"))
    valid = bool(
        meta.protected_forward_called
        and meta.backend_override_used
        and meta.faithful_backend_substitution
        and full_success
        and local_success
        and assignment_available
        and distribution_available
        and output_finite
        and not meta.fallback_solver_used
    )
    invalid_reason = "" if valid else (exc_msg or meta.invalid_reason or "backend unblock checks incomplete")
    return {
        "pair_id": pair_id,
        "graph_num_nodes0": int(len(graph.keypoints0)),
        "graph_num_nodes1": int(len(graph.keypoints1)),
        "graph_num_edges0": int(len(graph.edges0)),
        "graph_num_edges1": int(len(graph.edges1)),
        "protected_forward_called": bool(meta.protected_forward_called),
        "external_faithful_wrapper_used": bool(meta.external_faithful_wrapper_used),
        "original_solver_used": bool(full_out and full_out.get("original_solver_used")),
        "fallback_solver_used": bool(meta.fallback_solver_used),
        "solver_backend_requested": meta.solver_backend_requested,
        "solver_backend_actual": meta.solver_backend_actual,
        "backend_override_used": bool(meta.backend_override_used),
        "faithful_backend_substitution": bool(meta.faithful_backend_substitution),
        "full_solve_success": bool(full_success),
        "local_solve_success": bool(local_success),
        "assignment_available": assignment_available,
        "score_map_available": score_map_available,
        "distribution_available": distribution_available,
        "distribution_proxy_used": bool(full_out and full_out.get("distribution_proxy_used")),
        "output_finite": bool(output_finite),
        "exception_type": exc_type,
        "exception_message": exc_msg,
        "runtime_sec": float(time.perf_counter() - start),
        "valid_backend_unblock_result": valid,
        "invalid_reason": invalid_reason,
    }


def local_backend_row(pair_id, result, adapter, source_count, target_count):
    assignment = result.get("local_assignment")
    dist = result.get("local_distribution")
    score = result.get("local_score_map")
    finite = True
    for value in [assignment, dist, score]:
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
                finite = False
    meta = adapter.metadata
    local_success = bool(result.get("valid_local_result")) and finite and not bool(result.get("fallback_solver_used"))
    return {
        "pair_id": pair_id,
        "subgraph_id": int(result.get("subgraph_id", 0)),
        "subgraph_num_nodes0": int(source_count),
        "subgraph_num_nodes1": int(target_count),
        "protected_forward_called": bool(meta.protected_forward_called),
        "external_faithful_wrapper_used": bool(meta.external_faithful_wrapper_used),
        "original_solver_used": bool(result.get("original_solver_used")),
        "fallback_solver_used": bool(result.get("fallback_solver_used")),
        "solver_backend_requested": meta.solver_backend_requested,
        "solver_backend_actual": meta.solver_backend_actual,
        "backend_override_used": bool(meta.backend_override_used),
        "local_solve_success": bool(local_success),
        "local_assignment_available": assignment is not None,
        "local_score_map_available": score is not None,
        "local_distribution_available": dist is not None,
        "local_output_finite": bool(finite),
        "valid_local_backend_result": bool(local_success),
        "invalid_reason": result.get("invalid_reason", ""),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--max_pairs", type=int, default=3)
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--local_subgraph_size", type=int, default=4)
    parser.add_argument("--strict_method", default="true")
    parser.add_argument("--allow_fallback", default="false")
    parser.add_argument("--allow_cpu_scs_backend_override", default="true")
    parser.add_argument("--checkpoint_path", default="experiments/static/params/0001/params.pt")
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def read_audit_status(output_dir: str):
    path = os.path.join(output_dir, "cvxpy_scs_backend_check.csv")
    gpu_available = ""
    cpu_available = ""
    if not os.path.exists(path):
        return gpu_available, cpu_available
    with open(path, "r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    gpu_fail = any("_scs_gpu" in str(r.get("exception_message", "")) for r in rows)
    cpu_ok = any(
        r.get("test_name") in {"SCS_gpu_false_indirect", "SCS_indirect", "SCS_default"}
        and str(r.get("solve_success")).lower() == "true"
        for r in rows
    )
    return str(not gpu_fail), str(cpu_ok)


def update_method_fidelity_report(output_dir: str, status: str) -> None:
    path = os.path.join(output_dir, "gmatcher_fapmatcher_method_fidelity_report.md")
    if not os.path.exists(path) or not status.startswith("PASS"):
        return
    text = open(path, "r", encoding="utf-8").read()
    text = text.replace("- original local GMatcher adapter missing\n", "")
    text = text.replace("- diffusion node forgetting missing", "- diffusion / counterfactual node forgetting missing")
    if "clean-vs-forgotten sensitivity pipeline not yet complete" not in text:
        text += "\n## Backend Unblock Update\n\n"
        text += "- Original GraphNet / GMTracker backend callable with CPU SCS backend shim.\n"
        text += "- diffusion / counterfactual node forgetting missing\n"
        text += "- clean-vs-forgotten sensitivity pipeline not yet complete\n"
        text += "- sensitivity-weighted partition not yet driven by real measured sensitivity\n"
    write_text(path, text)


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    before_status = write_protected_diff_snapshot(
        os.path.join(args.output_dir, "protected_source_diff_before_solver_backend.txt")
    )
    if before_status != "CLEAN":
        print("GMATCHER_BACKEND_STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2

    shim_path = os.path.join(args.output_dir, "cvxpy_scs_backend_shim_calls.csv")
    if os.path.exists(shim_path):
        os.remove(shim_path)

    strict = str(args.strict_method).lower() == "true"
    allow_fallback = str(args.allow_fallback).lower() == "true"
    allow_override = str(args.allow_cpu_scs_backend_override).lower() == "true"
    metas = load_pair_metadata_local(args.pair_list, max_pairs=args.max_pairs)
    backend_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    blockers = []

    for meta in metas:
        adapter = GMatcherMiniAdapter(
            strict_method=strict,
            allow_fallback=allow_fallback,
            checkpoint_path=args.checkpoint_path,
            allow_cpu_scs_backend_override=allow_override,
            require_protected_forward_call=True,
            shim_record_path=shim_path,
        )
        case = select_case(meta, args.descriptor_npz_dir, args.max_keypoints)
        graph = adapter.build_graph(
            keypoints0=case.keypoints0,
            keypoints1=case.keypoints1,
            descriptors0=case.descriptors0,
            descriptors1=case.descriptors1,
            image0=meta.image0,
            image1=meta.image1,
            K0=meta.K0,
            K1=meta.K1,
            T_0to1=meta.T_0to1,
            pair_id=case.pair_id,
        )
        start = time.perf_counter()
        full_out = None
        local_success = False
        exc_type = ""
        exc_msg = ""
        try:
            full_out = adapter.solve_full(graph)
            sg_size0 = min(args.local_subgraph_size, len(graph.keypoints0))
            sg_size1 = min(args.local_subgraph_size, len(graph.keypoints1))
            subgraph = extract_local_subgraph(graph, list(range(sg_size0)), list(range(sg_size1)))
            subgraph["subgraph_id"] = 0
            local_bundle = run_all_local_subgraphs(adapter, graph, [subgraph])
            for result in local_bundle["local_results"]:
                row = local_backend_row(case.pair_id, result, adapter, sg_size0, sg_size1)
                local_rows.append(row)
                local_success = local_success or bool(row["valid_local_backend_result"])
        except Exception as exc:
            exc_type = type(exc).__name__
            exc_msg = str(exc)
            blockers.append(exc_msg)
        backend_rows.append(backend_row(case.pair_id, graph, adapter, full_out, local_success, start, exc_type, exc_msg))

    write_csv(os.path.join(args.output_dir, "gmatcher_adapter_backend_unblock.csv"), BACKEND_COLUMNS, backend_rows)
    write_csv(os.path.join(args.output_dir, "local_subgraph_backend_unblock.csv"), LOCAL_COLUMNS, local_rows)

    protected_after = write_protected_diff_snapshot(
        os.path.join(args.output_dir, "protected_source_diff_after_solver_backend.txt")
    )
    gpu_available, cpu_available = read_audit_status(args.output_dir)
    fallback_used = any(bool(r["fallback_solver_used"]) for r in backend_rows) or any(bool(r["fallback_solver_used"]) for r in local_rows)
    protected_called = any(bool(r["protected_forward_called"]) for r in backend_rows)
    shim_used = any(bool(r["backend_override_used"]) for r in backend_rows) or any(bool(r["backend_override_used"]) for r in local_rows)
    full_ok = any(bool(r["full_solve_success"]) for r in backend_rows)
    local_ok = any(bool(r["valid_local_backend_result"]) for r in local_rows)
    assignment_ok = any(bool(r["assignment_available"]) for r in backend_rows)
    distribution_ok = any(bool(r["distribution_available"]) for r in backend_rows)
    finite_ok = any(bool(r["output_finite"]) for r in backend_rows)
    valid_any = any(bool(r["valid_backend_unblock_result"]) for r in backend_rows)
    external_used = any(bool(r["external_faithful_wrapper_used"]) for r in backend_rows)

    if (
        valid_any
        and protected_called
        and shim_used
        and not fallback_used
        and full_ok
        and local_ok
        and assignment_ok
        and distribution_ok
        and finite_ok
        and protected_after == "CLEAN"
    ):
        status = "PASS_PROTECTED_FORWARD_CPU_SCS_SHIM"
    elif external_used and valid_any and protected_after == "CLEAN":
        status = "PASS_EXTERNAL_FAITHFUL_CPU_SCS"
    elif protected_called and not fallback_used and protected_after == "CLEAN":
        status = "PARTIAL"
    else:
        status = "FAIL"

    if status == "FAIL":
        blocker_text = "; ".join(sorted(set(b for b in blockers if b))) or "unknown backend unblock failure"
        intro = (
            "Current implementation cannot yet produce a valid GMatcher-based ScanNet-mini result. "
            f"The blocker is: {blocker_text}."
        )
    elif status == "PARTIAL":
        intro = "CPU SCS shim resolved or reached part of the protected path, but one or more backend checks remain incomplete."
    else:
        intro = "Protected GraphNet.forward completed under the CPU SCS backend shim without using a fallback solver."

    report = [
        "# GMatcher Adapter Backend Unblock Report",
        "",
        f"GMATCHER_BACKEND_STATUS: {status}",
        "",
        intro,
        "",
        "## Backend Cause",
        "",
        "- Previous failure: protected `GraphNet.forward` requested `prob.solve(solver=cp.SCS, gpu=True, use_indirect=True)` while `_scs_gpu` was unavailable.",
        f"- GPU SCS availability from audit: {gpu_available or 'audit not run'}",
        f"- CPU SCS availability from audit: {cpu_available or 'audit not run'}",
        "",
        "## Verification Summary",
        "",
        f"- Protected GraphNet.forward called: {protected_called}",
        f"- CVXPY backend shim used: {shim_used}",
        "- Backend shim change: SCS `gpu=True` rewritten to `gpu=False`; all other solve arguments preserved.",
        f"- External faithful wrapper used: {external_used}",
        f"- Fallback solver used: {fallback_used}",
        f"- Full graph solve succeeds: {full_ok}",
        f"- Local subgraph solve succeeds: {local_ok}",
        f"- Assignment available: {assignment_ok}",
        f"- Score map available: False",
        f"- Distribution/proxy available: {distribution_ok}",
        f"- Outputs finite: {finite_ok}",
        f"- Protected source diff: {protected_after}",
        f"- Ready for clean-vs-forgotten sensitivity: {status.startswith('PASS')}",
        "",
        "## Remaining Blockers",
        "",
    ]
    if status.startswith("PASS"):
        report.extend(
            [
                "- diffusion / counterfactual node forgetting missing",
                "- clean-vs-forgotten sensitivity pipeline not yet complete",
                "- sensitivity-weighted partition not yet driven by real measured sensitivity",
            ]
        )
    else:
        unique_blockers = sorted(set(b for b in blockers if b))
        report.extend([f"- {b}" for b in unique_blockers] or ["- See CSV invalid_reason fields."])
    write_text(os.path.join(args.output_dir, "gmatcher_adapter_backend_unblock_report.md"), "\n".join(report) + "\n")
    update_method_fidelity_report(args.output_dir, status)

    print(f"GMATCHER_BACKEND_STATUS: {status}")
    print(f"protected source diff status: {protected_after}")
    print(f"GPU SCS availability: {gpu_available or 'audit not run'}")
    print(f"CPU SCS availability: {cpu_available or 'audit not run'}")
    print(f"protected forward called: {protected_called}")
    print(f"backend shim used: {shim_used}")
    print(f"external faithful wrapper used: {external_used}")
    print(f"fallback solver used: {fallback_used}")
    print(f"full solve success: {full_ok}")
    print(f"local solve success: {local_ok}")
    print(f"assignment available: {assignment_ok}")
    print(f"distribution available: {distribution_ok}")
    print(f"ready for clean-vs-forgotten sensitivity: {status.startswith('PASS')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
