from __future__ import annotations

from pathlib import Path
from typing import Dict

from geotransformer_cpu_ext_adapter import (
    install_cpu_smoke_adapter,
    patch_torch_cuda_noop_for_cpu_smoke,
    patch_torch_view_fallback_for_cpu_smoke,
)
from geotransformer_forward_after_ext import run_forward_and_metrics


def run_cpu_adapter_forward(
    geotransformer_root: Path,
    checkpoint_path: Path,
    packed_data_dir: Path,
    max_pairs: int,
) -> Dict[str, object]:
    adapter_info = install_cpu_smoke_adapter()
    cuda_patch = patch_torch_cuda_noop_for_cpu_smoke()
    view_patch = patch_torch_view_fallback_for_cpu_smoke()
    result = run_forward_and_metrics(geotransformer_root, checkpoint_path, packed_data_dir, max_pairs)
    result["adapter_info"] = adapter_info
    result["cuda_patch"] = cuda_patch
    result["view_patch"] = view_patch
    return result
