# Stage 23: GeoTransformer Official CUDA Extension Smoke

This stage gates the official GeoTransformer CUDA-extension route for local
3DMatch smoke testing. It does not run FAPMatcher, does not call an LLM, and
does not use the previous CPU-smoke adapter.

The runner audits CUDA/GPU/toolchain availability, optionally checks whether a
CUDA-capable isolated environment can be used, builds the official
`geotransformer.ext` only when the toolchain is ready, and then runs a minimal
forward/metric smoke on the already packed Stage 20D pairs.

