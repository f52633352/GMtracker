# Stage 15B ScanNet Checkpoint Smoke

- protected_source_diff: `CLEAN`
- LoFTR checkpoint: `ALREADY_PRESENT` at `external\scannet_baselines\checkpoints\loftr\indoor_ds_new.ckpt`
- QuadTree checkpoint: `ALREADY_PRESENT` at `external\scannet_baselines\checkpoints\quadtree\indoor.ckpt`
- LoFTR dependency_ready: `False`
- QuadTree dependency_ready: `False`
- SuperGlue smoke AUC@5/10/20: `17.483098637825282` / `25.408215985579307` / `29.370774659456316`
- SuperGlue smoke P/MS: `48.074231177094376` / `12.760416666666666`
- same-pair FAPMatcher-SG comparison available: `False`
- next action: Install missing Python dependencies in an isolated environment, then rerun Stage 15B smoke.
