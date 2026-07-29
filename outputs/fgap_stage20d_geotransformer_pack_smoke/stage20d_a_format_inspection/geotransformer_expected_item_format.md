# GeoTransformer Expected 3DMatch Item Format

- Dataset class: `ThreeDMatchPairDataset`
- Dataset file: `D:\coding\C\GMTracker\external\threedmatch_baselines\GeoTransformer\geotransformer\datasets\registration\threedmatch\dataset.py`
- Demo file: `D:\coding\C\GMTracker\external\threedmatch_baselines\GeoTransformer\experiments\geotransformer.3dmatch.stage4.gse.k3.max.oacl.stage2.sinkhorn\demo.py`
- Minimum per-pair item keys:
  - `ref_points`
  - `src_points`
  - `ref_feats`
  - `src_feats`
  - `transform`

- Transform convention: source-to-reference 4x4 transform.
- Feature convention: one-valued `Nx1` float32 features are accepted by both official dataset and demo.
- Collate path: `registration_collate_fn_stack_mode`.
- Demo neighbor limits: `[38, 36, 36, 38]`.
- Collate-generated forward inputs:
  - `features`
  - `transform`
  - `lengths`
  - `points`
  - `neighbors`
  - `subsampling`
  - `upsampling`

Stage 20D uses the official demo-compatible item format rather than placeholder metadata.
