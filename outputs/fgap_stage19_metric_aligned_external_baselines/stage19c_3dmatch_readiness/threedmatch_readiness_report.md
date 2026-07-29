{
  "readiness": [
    {
      "baseline": "GeoTransformer",
      "repo_exists": true,
      "checkpoint_exists": false,
      "checkpoint_paths": "",
      "eval_script_exists": true,
      "eval_script_paths": "external/threedmatch_baselines/GeoTransformer/geotransformer/engine/base_tester.py;external/threedmatch_baselines/GeoTransformer/geotransformer/engine/single_tester.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/eval.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/eval_dgr.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn/test.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn/eval.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.kitti.stage5.gse.k3.max.oacl.stage2.sinkhorn/test.py;external/threedmatch_baselines/GeoTransformer/experiments/geotransformer.modelnet.rpmnet.stage4.gse.k3.max.oacl.stage2.sinkhorn/test.py",
      "data_root_exists": true,
      "supports_PIR": "unknown",
      "supports_FMR": true,
      "supports_IR": true,
      "supports_RR": true,
      "supports_RRE": true,
      "supports_RTE": true,
      "exact_PIR_labels_exist": false,
      "status": "BLOCKED"
    },
    {
      "baseline": "FCGF",
      "repo_exists": true,
      "checkpoint_exists": false,
      "checkpoint_paths": "",
      "eval_script_exists": true,
      "eval_script_paths": "external/threedmatch_baselines/FCGF/benchmark.py;external/threedmatch_baselines/FCGF/lib/eval.py;external/threedmatch_baselines/FCGF/scripts/benchmark_3dmatch.py;external/threedmatch_baselines/FCGF/scripts/benchmark_util.py;external/threedmatch_baselines/FCGF/scripts/test_kitti.py",
      "data_root_exists": true,
      "supports_PIR": "unknown",
      "supports_FMR": true,
      "supports_IR": true,
      "supports_RR": true,
      "supports_RRE": true,
      "supports_RTE": true,
      "exact_PIR_labels_exist": false,
      "status": "BLOCKED"
    }
  ],
  "missing": [
    {
      "baseline": "GeoTransformer",
      "asset": "checkpoint",
      "status": "missing_or_unresolved"
    },
    {
      "baseline": "GeoTransformer",
      "asset": "exact PIR labels",
      "status": "missing_or_unresolved"
    },
    {
      "baseline": "FCGF",
      "asset": "checkpoint",
      "status": "missing_or_unresolved"
    },
    {
      "baseline": "FCGF",
      "asset": "exact PIR labels",
      "status": "missing_or_unresolved"
    }
  ]
}