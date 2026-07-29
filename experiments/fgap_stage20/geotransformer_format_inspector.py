from __future__ import annotations

from pathlib import Path
from typing import Dict, List


EXPERIMENT_REL = Path("experiments") / "geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn"


def inspect_expected_format(geotransformer_root: Path) -> Dict[str, object]:
    dataset_file = geotransformer_root / "geotransformer" / "datasets" / "registration" / "threedmatch" / "dataset.py"
    demo_file = geotransformer_root / EXPERIMENT_REL / "demo.py"
    collate_file = geotransformer_root / "geotransformer" / "utils" / "data.py"
    model_file = geotransformer_root / EXPERIMENT_REL / "model.py"

    return {
        "dataset_class": "ThreeDMatchPairDataset",
        "dataset_file": str(dataset_file),
        "demo_file": str(demo_file),
        "collate_file": str(collate_file),
        "model_file": str(model_file),
        "minimum_item_keys": ["ref_points", "src_points", "ref_feats", "src_feats", "transform"],
        "metadata_keys": ["scene_name", "ref_frame", "src_frame", "overlap"],
        "official_metadata_pickle": "metadata/{subset}.pkl",
        "official_data_root": "data/",
        "official_point_cloud_loader": "torch.load(dataset_root/data/{metadata['pcd0']})",
        "feature_convention": "ref_feats/src_feats are one-valued Nx1 float32 arrays in official dataset and demo.",
        "transform_convention": "4x4 transform maps source points into reference coordinates.",
        "collate_function": "registration_collate_fn_stack_mode",
        "collate_outputs": ["features", "points", "lengths", "neighbors", "subsampling", "upsampling", "batch_size"],
        "default_demo_neighbor_limits": [38, 36, 36, 38],
        "forward_required_keys": ["features", "transform", "lengths", "points", "neighbors", "subsampling", "upsampling"],
        "forward_output_keys_expected": [
            "ref_points",
            "src_points",
            "ref_points_f",
            "src_points_f",
            "ref_points_c",
            "src_points_c",
            "ref_feats_c",
            "src_feats_c",
            "ref_node_corr_indices",
            "src_node_corr_indices",
            "ref_corr_points",
            "src_corr_points",
            "corr_scores",
            "estimated_transform",
            "gt_node_corr_indices",
            "gt_node_corr_overlaps",
        ],
    }


def loader_trace_rows(info: Dict[str, object]) -> List[Dict[str, str]]:
    rows = [
        {
            "stage": "dataset_item",
            "source": str(info["dataset_file"]),
            "evidence": "ThreeDMatchPairDataset.__getitem__ returns ref_points/src_points/ref_feats/src_feats/transform.",
        },
        {
            "stage": "demo_item",
            "source": str(info["demo_file"]),
            "evidence": "demo.py builds ref/src arrays from npy files and one-valued features before stack collate.",
        },
        {
            "stage": "collate",
            "source": str(info["collate_file"]),
            "evidence": "registration_collate_fn_stack_mode concatenates ref/src features and builds points/lengths/neighbors.",
        },
        {
            "stage": "model_forward",
            "source": str(info["model_file"]),
            "evidence": "GeoTransformer.forward consumes features, transform, points, lengths, neighbors/subsampling/upsampling.",
        },
    ]
    return rows


def expected_format_markdown(info: Dict[str, object]) -> str:
    lines = [
        "# GeoTransformer Expected 3DMatch Item Format",
        "",
        f"- Dataset class: `{info['dataset_class']}`",
        f"- Dataset file: `{info['dataset_file']}`",
        f"- Demo file: `{info['demo_file']}`",
        "- Minimum per-pair item keys:",
    ]
    lines.extend(f"  - `{key}`" for key in info["minimum_item_keys"])
    lines.extend(
        [
            "",
            "- Transform convention: source-to-reference 4x4 transform.",
            "- Feature convention: one-valued `Nx1` float32 features are accepted by both official dataset and demo.",
            "- Collate path: `registration_collate_fn_stack_mode`.",
            "- Demo neighbor limits: `[38, 36, 36, 38]`.",
            "- Collate-generated forward inputs:",
        ]
    )
    lines.extend(f"  - `{key}`" for key in info["forward_required_keys"])
    lines.extend(
        [
            "",
            "Stage 20D uses the official demo-compatible item format rather than placeholder metadata.",
        ]
    )
    return "\n".join(lines) + "\n"
