# Stage 29: All-Recovered 80-Pair CPU-Smoke Locked-Config Evaluation

This stage evaluates all recovered local 3DMatch pairs, up to 80, using the locked Stage 28 LLM/Student config.

It remains CPU-smoke only:

- no CUDA build
- no LLM API calls
- no official GeoTransformer benchmark claim
- no full 3DMatch benchmark claim
- no 80-pair tuning of the main config
- metrics are freshly recomputed from actual retained correspondence IDs

