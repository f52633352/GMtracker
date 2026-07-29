import os
from typing import Dict


def build_gmatcher_adapter_contract(checkpoint_path: str | None = None) -> Dict[str, object]:
    ckpt = checkpoint_path or "experiments/static/params/0001/params.pt"
    return {
        "original_solver_class": "GraphNet",
        "original_solver_function": "GraphNet.forward",
        "original_solver_import_path": "GMMOT.gmatching.GraphNet",
        "original_solver_file_path": "GMMOT/gmatching.py",
        "wrapper_function": "GMMOT.assignment.quadratic_matching / graph_matching for MOT",
        "required_inputs": [
            "U_src: torch.Tensor [1, 512, n_src]",
            "U_tgt: torch.Tensor [1, 512, n_tgt]",
            "kf_gate: torch.Tensor/array [n_src, n_tgt], -1 means gated",
            "reid_thr: float",
            "iou: torch.Tensor [n_src, n_tgt]",
            "start_src/end_src: complete graph incidence index matrices [n_src, n_src]",
            "start_tgt/end_tgt: complete graph incidence index matrices [n_tgt, n_tgt]",
            "seq_name: must be listed in cfg.DATA.STATIC or cfg.DATA.MOVING",
            "inverse_flag: bool, used when wrapper swaps rectangular inputs",
        ],
        "required_dtypes": "float32 tensors for features, IoU, gates and incidence; int-like values allowed for incidence after tensor conversion",
        "normalization": "original code expects ReID-like 512D features; adapter L2-normalizes SuperPoint descriptors and pads/truncates to 512D",
        "checkpoint_path": ckpt,
        "checkpoint_exists": os.path.exists(ckpt),
        "node_affinity_required": True,
        "edge_affinity_required": True,
        "graph_edges_required": "Original GraphNet internally builds complete directed edge pair matrices from start/end index matrices.",
        "returns_assignment": True,
        "returns_score_map": False,
        "returns_matching_probability": False,
        "returns_intermediate_matrix": False,
        "returns_threshold_flag": True,
        "rectangular_supported": "Yes through assignment wrapper input swap; direct adapter swaps so source count >= target count.",
        "small_local_subgraph_supported": "Yes for n>=1 in principle; QP/SCS and Cholesky may fail on some sizes.",
        "mot_specific_assumptions": [
            "512D ReID feature distribution",
            "MOT IoU matrix",
            "Kalman gate matrix",
            "seq_name static/moving camera branch",
            "checkpoint trained for MOT association",
        ],
        "generic_descriptor_acceptance": "Not native. Adapter can pad L2-normalized SuperPoint descriptors to 512D, but this is a cross-domain adapter and must be audited.",
        "distribution_proxy": "GraphNet.forward returns assignment only; adapter derives assignment one-hot distribution proxy and labels distribution_proxy_used=True.",
        "exact_blockers_if_any": [
            "No native ScanNet/GMatcher checkpoint is present; available checkpoint is MOT GMTracker params.pt.",
            "GraphNet.forward does not accept a candidate mask without protected source modification.",
            "Score map is not returned by protected forward; distribution proxy is assignment-derived.",
        ],
    }


def contract_to_markdown(contract: Dict[str, object]) -> str:
    lines = ["# GMatcher / GMTracker Adapter Contract", ""]
    for key, value in contract.items():
        lines.append(f"## {key}")
        if isinstance(value, list):
            lines.extend([f"- {item}" for item in value])
        else:
            lines.append(str(value))
        lines.append("")
    return "\n".join(lines)

