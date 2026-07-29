# Stage 27: CPU-Smoke Raw Correspondence Serialization and Fresh Metric Recompute

This stage reruns the GeoTransformer CPU-smoke forward path and persists raw
correspondence arrays. It then creates stable IDs from actual source/reference
point indices and recomputes 3DMatch-style smoke metrics from retained
correspondence sets.

It does not call the LLM API, does not touch CUDA/toolchains, and does not claim
official GeoTransformer or full 3DMatch benchmark results.

