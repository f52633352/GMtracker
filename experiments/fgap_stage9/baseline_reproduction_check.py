from typing import Dict


def baseline_reproduction_check(inventory: Dict[str, object]) -> Dict[str, object]:
    mot = inventory["MOT17"]
    scan = inventory["ScanNet"]
    threed = inventory["3DMatch"]
    return {
        "MOT17": {
            "original_gmtracker_checkpoints_available": bool(mot["original_checkpoint_exists_locally"]),
            "full_mot17_data_available": bool(mot["required_dataset_exists_locally"]),
            "original_evaluation_script_available": bool(mot["original_evaluation_script_exists_locally"]),
            "previous_runs_used_original_detector_features": False,
            "previous_runs_same_frames_sequences_as_paper": False,
            "reproduction_status": "controlled_subset_not_official_reproduction",
            "reason": mot["reason"],
        },
        "ScanNet": {
            "original_scannet_full_data_available": bool(scan["full_dataset_exists_locally"]),
            "only_sample_pairs_available": bool(scan["required_dataset_exists_locally"]),
            "original_gmatcher_scannet_code_checkpoint_available": False,
            "original_image_matching_eval_script_available": bool(scan["original_evaluation_script_exists_locally"]),
            "previous_runs_use_superglue_sample_images_only": True,
            "previous_runs_use_frozen_mot_graphnet_adapter": True,
            "recovered_superglue_sanity_is_official": False,
            "reproduction_status": "not_reproduced_adapter_mini_only",
            "reason": scan["reason"],
        },
        "3DMatch": {
            "full_3dmatch_benchmark_data_available": bool(threed["full_dataset_exists_locally"]),
            "original_geotransformer_graph_matching_code_checkpoint_available": False,
            "official_patch_superpoint_overlap_labels_available": False,
            "exact_pir_available": False,
            "pir_proxy_used": True,
            "reproduction_status": "not_reproduced_mini_proxy_only",
            "reason": threed["reason"],
        },
    }


def check_markdown(check: Dict[str, object]) -> str:
    lines = ["# Baseline Reproduction Check", ""]
    for dataset, item in check.items():
        lines.extend([f"## {dataset}", ""])
        for key, value in item.items():
            lines.append(f"- {key}: {value}")
        lines.append("")
    return "\n".join(lines)
