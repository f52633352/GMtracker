from __future__ import annotations

from typing import Dict


def integration_plan(geo_ready: bool, fcgf_ready: bool) -> Dict[str, object]:
    feasible = bool(geo_ready or fcgf_ready)
    return {
        "fapmatcher_integration_feasible": feasible,
        "geotransformer_plan": (
            "Use GeoTransformer superpoints/descriptors as nodes, mutual correspondences as candidate edges, "
            "local geometric neighborhoods as graph edges, DDPM descriptor forgetting for node probes, edge mask/drop "
            "for structural probes, measured clean-vs-forgotten correspondence distribution sensitivity, then "
            "sensitivity-weighted local registration partitions."
        ),
        "fcgf_plan": (
            "Use FCGF descriptors and candidate correspondences, construct local geometric graph over points, apply "
            "descriptor diffusion forgetting and edge masking, measure sensitivity from correspondence score shifts, "
            "then partition and aggregate local registration results."
        ),
        "blocker": "" if feasible else "Baseline smoke is not ready; do not implement FAPMatcher integration until checkpoint/dependency/data readiness is resolved.",
    }

