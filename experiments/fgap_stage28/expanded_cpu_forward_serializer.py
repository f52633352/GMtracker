from __future__ import annotations

from pathlib import Path
from typing import Dict

from experiments.fgap_stage27.geotransformer_cpu_forward_serializer import rerun_forward_serialize


def rerun_expanded_forward(
    repo_root: Path,
    geotransformer_root: Path,
    checkpoint: Path,
    packed_data_dir: Path,
    max_pairs: int,
    output_dir: Path,
) -> Dict[str, object]:
    return rerun_forward_serialize(repo_root, geotransformer_root, checkpoint, packed_data_dir, max_pairs, output_dir)

