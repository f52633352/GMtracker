# Final Caveats

- MOT17 is a controlled subset, not official MOTChallenge.
- ScanNet is a LoFTR-backed metric-aligned external baseline, not original GMatcher.
- 3DMatch is GeoTransformer CPU-smoke, not official CUDA GeoTransformer.
- Exact PIR labels are unavailable; PIR_proxy is not official PIR.
- MOT17 full-fidelity improves pruning but has MOTA/ID-switch/HOTA trade-offs.
- Confidence top-p may outperform full-fidelity in some MOT metrics.
- No SOTA or official benchmark claims are allowed.
