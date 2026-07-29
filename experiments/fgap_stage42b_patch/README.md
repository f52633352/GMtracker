# Stage42B-Patch

Fixes GeoTransformer official metric collection and prepares Stage42C adapter discovery.

## Scope

- Parse official aggregate metrics only from `geotransformer_eval_lgr.log` aggregate lines:
  - `Coarse Matching, PIR: ...`
  - `Fine Matching, FMR: ..., IR: ...`
  - `Registration, RR: ..., mean_RRE: ..., mean_RTE: ..., median_RRE: ..., median_RTE: ...`
- Preserve `geotransformer_test.log` final `CRIT` summary separately as `test_py_pair_generation_summary`.
- Inspect official GeoTransformer `.npz` outputs for candidate Stage42C adapter keys.
- Do not compute FAPMatcher official metrics.

## Command

```bash
python experiments/fgap_stage42b_patch/run_stage42b_patch.py \
  --repo_root /mnt/sdc-8T/gyy_Data/fapmatcher_3dmatch/GMTracker \
  --stage42b_dir /mnt/sdc-8T/gyy_Data/fapmatcher_3dmatch/GMTracker/outputs/fgap_stage42b_linux_geotransformer_runtime_restore \
  --geotransformer_root /mnt/sdc-8T/gyy_Data/fapmatcher_3dmatch/external/GeoTransformer \
  --output_dir /mnt/sdc-8T/gyy_Data/fapmatcher_3dmatch/GMTracker/outputs/fgap_stage42b_metric_parser_patch \
  --fix_metric_parser \
  --parse_test_summary \
  --inspect_npz_schema \
  --write_stage42c_readiness \
  --strict_no_fabrication \
  --strict_eval_lgr_aggregate_only \
  --strict_no_cpu_smoke_as_official
```

## Outputs

- `fixed_official_geotransformer_metrics.json`
- `fixed_official_geotransformer_metrics.csv`
- `fixed_metric_parser_report.md`
- `test_py_summary_metrics.json`
- `test_py_summary_metrics.csv`
- `npz_schema_inventory.json`
- `npz_schema_inventory.csv`
- `npz_schema_report.md`
- `stage42c_readiness_report.md`
- `stage42b_patch_dashboard.json`

