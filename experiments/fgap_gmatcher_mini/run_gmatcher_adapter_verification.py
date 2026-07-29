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

from experiments.fgap_gmatcher_mini.gmatcher_adapter_contract import build_gmatcher_adapter_contract, contract_to_markdown
from experiments.fgap_gmatcher_mini.gmatcher_fapmatcher_adapter import GMatcherMiniAdapter
from experiments.fgap_gmatcher_mini.local_subgraph_matching import extract_local_subgraph, run_all_local_subgraphs
from experiments.fgap_gmatcher_mini.match_aggregation import aggregate_local_matches_with_policy


VERIFY_COLUMNS = [
    "pair_id",
    "test_name",
    "graph_num_nodes0",
    "graph_num_nodes1",
    "graph_num_edges0",
    "graph_num_edges1",
    "solver_name",
    "solver_file_path",
    "checkpoint_path",
    "original_solver_used",
    "fallback_solver_used",
    "fallback_reason",
    "full_solve_success",
    "local_solve_success",
    "assignment_available",
    "score_map_available",
    "distribution_available",
    "distribution_proxy_used",
    "output_finite",
    "runtime_sec",
    "valid_adapter_result",
    "invalid_reason",
]

LOCAL_COLUMNS = [
    "pair_id",
    "subgraph_id",
    "subgraph_num_nodes0",
    "subgraph_num_nodes1",
    "original_solver_used",
    "fallback_solver_used",
    "local_assignment_available",
    "local_score_map_available",
    "local_distribution_available",
    "local_output_finite",
    "valid_local_result",
    "invalid_reason",
]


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


def finite_output(out: Dict[str, object]) -> bool:
    for key in ["matching_distribution", "thr_flag"]:
        value = out.get(key)
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr).any() or np.isinf(arr).any():
                return False
    assignment = out.get("assignment")
    if assignment is not None:
        arr = np.asarray(assignment)
        if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
            return False
    return True


def make_row(pair_id, test_name, graph, adapter, start, full_out=None, local_ok=False, error=""):
    out = full_out or {}
    assignment_available = out.get("assignment") is not None
    distribution_available = out.get("matching_distribution") is not None
    score_map_available = out.get("score_map") is not None
    original = bool(out.get("original_solver_used", False))
    fallback = bool(out.get("fallback_solver_used", False))
    finite = finite_output(out) if out else False
    valid = original and not fallback and assignment_available and distribution_available and finite
    return {
        "pair_id": pair_id,
        "test_name": test_name,
        "graph_num_nodes0": int(len(graph.keypoints0)),
        "graph_num_nodes1": int(len(graph.keypoints1)),
        "graph_num_edges0": int(len(graph.edges0)),
        "graph_num_edges1": int(len(graph.edges1)),
        "solver_name": adapter.metadata.solver_name,
        "solver_file_path": adapter.metadata.solver_file_path,
        "checkpoint_path": adapter.checkpoint_path or "",
        "original_solver_used": original,
        "fallback_solver_used": fallback,
        "fallback_reason": adapter.metadata.invalid_reason,
        "full_solve_success": bool(test_name == "full_solve" and valid),
        "local_solve_success": bool(local_ok),
        "assignment_available": bool(assignment_available),
        "score_map_available": bool(score_map_available),
        "distribution_available": bool(distribution_available),
        "distribution_proxy_used": bool(out.get("distribution_proxy_used", False)),
        "output_finite": bool(finite),
        "runtime_sec": float(time.perf_counter() - start),
        "valid_adapter_result": bool(valid),
        "invalid_reason": "" if valid else (error or "adapter result invalid"),
    }


def local_row(pair_id, result, source_count, target_count):
    assignment = result.get("local_assignment")
    dist = result.get("local_distribution")
    score = result.get("local_score_map")
    finite = True
    for value in [assignment, dist, score]:
        if value is not None:
            arr = np.asarray(value)
            if np.isnan(arr.astype(float)).any() or np.isinf(arr.astype(float)).any():
                finite = False
    return {
        "pair_id": pair_id,
        "subgraph_id": int(result.get("subgraph_id", 0)),
        "subgraph_num_nodes0": int(source_count),
        "subgraph_num_nodes1": int(target_count),
        "original_solver_used": bool(result.get("original_solver_used")),
        "fallback_solver_used": bool(result.get("fallback_solver_used")),
        "local_assignment_available": assignment is not None,
        "local_score_map_available": score is not None,
        "local_distribution_available": dist is not None,
        "local_output_finite": bool(finite),
        "valid_local_result": bool(result.get("valid_local_result")) and finite,
        "invalid_reason": result.get("invalid_reason", ""),
    }


class PairMeta:
    def __init__(self, image0, image1, K0, K1, T_0to1):
        self.image0 = image0
        self.image1 = image1
        self.K0 = K0
        self.K1 = K1
        self.T_0to1 = T_0to1


class DescriptorCase:
    pass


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    parser.add_argument("--descriptor_npz_dir", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    parser.add_argument("--max_pairs", type=int, default=3)
    parser.add_argument("--max_keypoints", type=int, default=64)
    parser.add_argument("--local_subgraph_size", type=int, default=4)
    parser.add_argument("--strict_method", default="true")
    parser.add_argument("--allow_fallback", default="false")
    parser.add_argument("--checkpoint_path", default="experiments/static/params/0001/params.pt")
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.output_dir)
    if protected_diff():
        print("GMATCHER_ADAPTER_STATUS: FAIL")
        print("protected source diff status: DIRTY")
        return 2

    contract = build_gmatcher_adapter_contract(args.checkpoint_path)
    write_text(os.path.join(args.output_dir, "gmatcher_adapter_contract.md"), contract_to_markdown(contract))

    strict = str(args.strict_method).lower() == "true"
    allow_fallback = str(args.allow_fallback).lower() == "true"
    adapter = GMatcherMiniAdapter(strict_method=strict, allow_fallback=allow_fallback, checkpoint_path=args.checkpoint_path)
    metas = load_pair_metadata_local(args.pair_list, max_pairs=args.max_pairs)
    verify_rows: List[Dict[str, object]] = []
    local_rows: List[Dict[str, object]] = []
    aggregation_results = []
    blockers = []

    for meta in metas:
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
        full_error = ""
        try:
            full_out = adapter.solve_full(graph)
        except Exception as exc:
            full_error = str(exc)
            blockers.append(full_error)
        verify_rows.append(make_row(case.pair_id, "full_solve", graph, adapter, start, full_out=full_out, error=full_error))

        sg_size0 = min(args.local_subgraph_size, len(graph.keypoints0))
        sg_size1 = min(args.local_subgraph_size, len(graph.keypoints1))
        subgraph = extract_local_subgraph(graph, list(range(sg_size0)), list(range(sg_size1)))
        subgraph["subgraph_id"] = 0
        start = time.perf_counter()
        local_bundle = run_all_local_subgraphs(adapter, graph, [subgraph])
        valid_local = any(r.get("valid_local_result") for r in local_bundle["local_results"])
        verify_rows.append(make_row(case.pair_id, "local_solve", graph, adapter, start, full_out=local_bundle["local_results"][0].get("raw_output"), local_ok=valid_local, error=local_bundle["local_results"][0].get("invalid_reason", "")))
        for result in local_bundle["local_results"]:
            local_rows.append(local_row(case.pair_id, result, sg_size0, sg_size1))
        aggregation_results.append(aggregate_local_matches_with_policy(local_bundle["local_results"]))

    write_csv(os.path.join(args.output_dir, "gmatcher_adapter_verification.csv"), VERIFY_COLUMNS, verify_rows)
    write_csv(os.path.join(args.output_dir, "local_subgraph_matching_verification.csv"), LOCAL_COLUMNS, local_rows)

    full_ok = any(r["test_name"] == "full_solve" and r["valid_adapter_result"] for r in verify_rows)
    local_ok = any(r["valid_local_result"] for r in local_rows)
    fallback_used = any(r["fallback_solver_used"] for r in verify_rows) or any(r["fallback_solver_used"] for r in local_rows)
    distribution_ok = any(r["distribution_available"] for r in verify_rows)
    assignment_ok = any(r["assignment_available"] for r in verify_rows)
    finite_ok = all(bool(r["output_finite"]) or not bool(r["valid_adapter_result"]) for r in verify_rows)
    aggregation_ok = any(r.get("aggregation_valid") for r in aggregation_results)
    if full_ok and local_ok and assignment_ok and distribution_ok and finite_ok and aggregation_ok and not fallback_used:
        status = "PASS"
    elif adapter.metadata.original_solver_available and not fallback_used:
        status = "PARTIAL"
    else:
        status = "FAIL"

    unique_blockers = sorted(set(b for b in blockers if b))
    if status == "FAIL":
        intro = "Current implementation cannot yet produce a valid GMatcher-based ScanNet-mini result. The blocker is: " + ("; ".join(unique_blockers) if unique_blockers else "unknown adapter failure")
    elif status == "PARTIAL":
        intro = "Adapter is partially ready: original solver is importable, but one or more verification checks failed."
    else:
        intro = "Adapter verification passed for the small ScanNet-mini smoke setting."

    report = [
        "# GMatcher Adapter Verification Report",
        "",
        f"GMATCHER_ADAPTER_STATUS: {status}",
        "",
        intro,
        "",
        "## Original Solver",
        "",
        "- Class/function called: `GMMOT.gmatching.GraphNet.forward`",
        "- Protected solver file: `GMMOT/gmatching.py`",
        f"- Checkpoint: `{args.checkpoint_path}`",
        f"- Fallback used: {fallback_used}",
        "",
        "## Inputs Passed",
        "",
        "- Real ScanNet-mini SuperPoint keypoints and descriptors from descriptor NPZ.",
        "- Descriptors are L2-normalized and padded/truncated to 512D for GraphNet input.",
        "- `kf_gate` is all zeros and `iou` is all ones because ScanNet does not have MOT Kalman gates or boxes.",
        "- Complete-graph start/end incidence matrices are generated with `utils.build_graphs.gh`.",
        "",
        "## Outputs",
        "",
        f"- Full solve success: {full_ok}",
        f"- Local solve success: {local_ok}",
        f"- Assignment available: {assignment_ok}",
        "- Score map available from protected forward: False",
        f"- Distribution/proxy available: {distribution_ok}",
        f"- Aggregation valid: {aggregation_ok}",
        "",
        "## Sensitivity Readiness",
        "",
        "The adapter can support clean-vs-forgotten sensitivity only if full/local solve succeeds. The protected forward does not expose a soft score map, so the current adapter labels the assignment one-hot output as `distribution_proxy_used=True`.",
        "",
        "## Blockers",
        "",
    ]
    if unique_blockers:
        report.extend([f"- {b}" for b in unique_blockers])
    else:
        report.append("- None for this smoke verification.")
    report.extend(
        [
            "",
            "## Local Subgraph Matching",
            "",
            f"- Local rows: {len(local_rows)}",
            f"- Valid local rows: {sum(bool(r['valid_local_result']) for r in local_rows)}",
            "",
        ]
    )
    write_text(os.path.join(args.output_dir, "gmatcher_adapter_verification_report.md"), "\n".join(report))
    write_text(os.path.join(args.output_dir, "local_subgraph_matching_verification_report.md"), "\n".join(report))

    print(f"GMATCHER_ADAPTER_STATUS: {status}")
    print(f"protected source diff status: {'CLEAN' if not protected_diff() else 'DIRTY'}")
    print(f"original solver called in any row: {any(r['original_solver_used'] for r in verify_rows)}")
    print(f"fallback used: {fallback_used}")
    print(f"full solve success: {full_ok}")
    print(f"local solve success: {local_ok}")
    print(f"assignment available: {assignment_ok}")
    print("score map available: False")
    print(f"distribution/proxy available: {distribution_ok}")
    print(f"aggregation valid: {aggregation_ok}")
    if unique_blockers:
        print("adapter blockers: " + "; ".join(unique_blockers[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
