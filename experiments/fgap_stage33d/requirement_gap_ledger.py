CORE_REQUIREMENTS = [
    "LLM Teacher",
    "Student importance",
    "importance vs sensitivity separation",
    "diffusion-style node forgetting",
    "edge forgetting",
    "measured sensitivity",
    "sensitivity-weighted partition",
    "local matching / aggregation",
    "candidate reduction",
    "fresh metrics from actual retained IDs where applicable",
]

METRIC_REQUIREMENTS = {
    "MOT17": ["MOTA", "IDF1", "FP", "FN", "IDs", "Precision", "Recall", "HOTA", "MT", "ML"],
    "ScanNet": ["AUC@5", "AUC@10", "AUC@20", "P", "MS"],
    "3DMatch": ["PIR", "FMR", "IR", "RR", "RRE", "RTE"],
}

REPRO_REQUIREMENTS = [
    "original ScanNet/GMatcher track",
    "original 3DMatch/GeoTransformer official CUDA track",
    "MOT official benchmark if required",
    "same-split baseline vs method",
    "final locked rerun",
]
