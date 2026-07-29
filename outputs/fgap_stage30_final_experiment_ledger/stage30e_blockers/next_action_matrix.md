# Stage 30 Blocker and Next-Action Matrix

## official 3DMatch GeoTransformer CUDA extension
- Impact: Prevents official GeoTransformer/3DMatch benchmark claim.
- Resolution: Use CUDA-capable Linux/WSL or install supported CUDA/NVCC/MSVC route with approval.
- Required now: no, if CPU-smoke claims are acceptable
- Risk: high

## exact PIR labels unavailable
- Impact: Prevents exact PIR reporting; PIR remains unavailable rather than proxy.
- Resolution: Locate official overlap labels or implement clearly labeled proxy only.
- Required now: no for CPU-smoke, yes for official-style 3DMatch PIR
- Risk: medium

## original ScanNet/GMatcher assets unavailable
- Impact: Prevents original GMatcher reproduction or improvement claim.
- Resolution: Acquire author/original experiment code, checkpoints, configs, and eval scripts.
- Required now: no, if LoFTR external-baseline framing is acceptable
- Risk: high

## MOT official benchmark not run
- Impact: MOT evidence remains controlled-subset only; HOTA unavailable.
- Resolution: Run official MOTChallenge/TrackEval protocol if needed.
- Required now: depends on desired MOT claim strength
- Risk: medium

## 3DMatch remains CPU-smoke
- Impact: No official benchmark/full benchmark/original reproduction claim.
- Resolution: Resolve official extension and official evaluation assets.
- Required now: no, if clearly labeled CPU-smoke
- Risk: medium
