# Stage 20D GeoTransformer Pack Smoke

- Protected source diff: `CLEAN`
- Expected minimum item keys: `ref_points, src_points, ref_feats, src_feats, transform`
- Packed pair count: `5`
- Forward success count: `0`
- Exact PIR available: `false`
- PIR_proxy used: `false`
- FAPMatcher integration feasible: `false`
- Blockers: `BLOCKED_COLLATE_FORMAT; BLOCKED_GEOTRANSFORMER_EXTENSION; BLOCKED_METRIC_ADAPTER_NO_FORWARD_OUTPUTS`

This stage only builds/runs a GeoTransformer baseline smoke path; it does not implement FAPMatcher integration.
