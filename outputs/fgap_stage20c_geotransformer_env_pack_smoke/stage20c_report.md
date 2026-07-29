{
  "protected_source_diff": "CLEAN",
  "isolated_env_created": false,
  "python_version_used": "Python 3.8.20",
  "open3d_ready": true,
  "geotransformer_import_ready": true,
  "checkpoint_load_ready": true,
  "recovered_pair_count": 5,
  "packed_pair_count": 5,
  "data_format_ready": false,
  "geotransformer_smoke_run": false,
  "geotransformer_metrics": {},
  "exact_pir_available": false,
  "pir_proxy_used": false,
  "fapmatcher_integration_feasible": false,
  "blockers": [
    "BLOCKED_DATA_FORMAT",
    "DATA_FORMAT_ADAPTER_BLOCKED"
  ],
  "recommended_next_action": "Use the isolated Python 3.8 environment only if Open3D/GeoTransformer imports pass; otherwise create a GeoTransformer-compatible Python 3.8/3.9 env manually. Then implement an official pack-format adapter from Stage6 pairs before running baseline smoke."
}