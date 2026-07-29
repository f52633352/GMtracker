# Stage 17D: Cloned Repository Audit

## SuperGluePretrainedNetwork
- Path: `D:/coding/C/GMTracker/external/scannet_baselines/LoFTR/third_party/SuperGluePretrainedNetwork`
- Exists: `True`
- Remote: `https://github.com/zju3dv/LoFTR.git`
- Commit: `df7ca80f917334b94cfbe32cc2901e09a80e70a8`
- Likely role: `EXTERNAL_SCANNET_BASELINE`
- Runnable on current mini data: `no`
- Notes: no local checkpoint found inside repo

## LoFTR
- Path: `D:/coding/C/GMTracker/external/scannet_baselines/LoFTR`
- Exists: `True`
- Remote: `https://github.com/zju3dv/LoFTR.git`
- Commit: `df7ca80f917334b94cfbe32cc2901e09a80e70a8`
- Likely role: `EXTERNAL_SCANNET_BASELINE`
- Runnable on current mini data: `maybe_with_assets`
- Notes: no local checkpoint found inside repo

## QuadTreeAttention
- Path: `D:/coding/C/GMTracker/external/scannet_baselines/QuadTreeAttention/QuadTreeAttention`
- Exists: `True`
- Remote: `https://github.com/Tangshitao/QuadtreeAttention.git`
- Commit: `549a1efa167308bf444472032d7a90837ea73f69`
- Likely role: `SUPPORTING_BASELINE_OR_POSSIBLE_SCANNET_TRACK_COMPONENT`
- Runnable on current mini data: `no`
- Notes: no local checkpoint found inside repo; previous Stage 15D blocked by score_computation_cuda extension

## GeoTransformer
- Path: `D:/coding/C/GMTracker/external/threedmatch_baselines/GeoTransformer`
- Exists: `True`
- Remote: `https://github.com/qinzheng93/GeoTransformer.git`
- Commit: `e7a135af4c318ff3b8d7f6c963df094d7e4ea540`
- Likely role: `EXTERNAL_3DMATCH_BASELINE`
- Runnable on current mini data: `maybe_with_assets`
- Notes: no local checkpoint found inside repo; previous Stage 13B/14 indicated checkpoint/data/eval readiness incomplete

## FCGF
- Path: `D:/coding/C/GMTracker/external/threedmatch_baselines/FCGF`
- Exists: `True`
- Remote: `https://github.com/chrischoy/FCGF.git`
- Commit: `0612340ead256adb5449da8088f506e947e44b4c`
- Likely role: `SUPPORTING_3DMATCH_FEATURE_BASELINE`
- Runnable on current mini data: `maybe_with_assets`
- Notes: no local checkpoint found inside repo
