# Stage 26: Instrumented 3DMatch CPU-Smoke LLM/Student Causal Rerun

This stage reuses Stage 24 LLM labels and the Stage 24 Student model. It does
not call the LLM API and does not touch CUDA/toolchains.

Because Stage 20F did not serialize raw GeoTransformer correspondence arrays,
this stage creates rank-surrogate stable IDs from saved forward counts and
marks metric provenance explicitly. It is an instrumented CPU-smoke decision
trace, not an official GeoTransformer or full 3DMatch benchmark.

