# Stage 17A: Original Track Definition

This audit uses a strict definition of an original experimental track.

An original track is not merely a strong external baseline. It requires the
experiment route used by the reference paper: code path, backbone/model,
checkpoint/config, input data format, and metric computation used for the
reported table.

## ScanNet Target

The ScanNet original track would include:

- the GMatcher / graph-matching image-matching pipeline if this is the target
  paper's reported ScanNet route;
- QuadTree / LoFTR / SuperGlue components only if the reference paper explicitly
  used that pipeline as its reported ScanNet experiment;
- ScanNet pair-list/data preparation compatible with the reported protocol;
- AUC@5, AUC@10, AUC@20, precision, and matching-score evaluation;
- the pretrained checkpoint and config used for the reported table, or an
  official documented checkpoint link;
- a minimal smoke path that can execute the same experiment logic on a reduced
  local subset.

## 3DMatch Target

The 3DMatch original track would include:

- the original GeoTransformer or graph-matching-enhanced registration pipeline
  used by the reference paper;
- 3DMatch descriptors, superpoints, patches, or overlap labels in the expected
  data format;
- PIR, FMR, IR, RR, RRE, and RTE evaluation if these are reported;
- exact PIR labels if exact PIR is claimed;
- the pretrained checkpoint and config used for the reported table, or an
  official documented checkpoint link;
- a minimal smoke path that can execute the same experiment logic on a reduced
  local subset.

## Non-Original Examples

- SuperGlue, LoFTR, or GeoTransformer by themselves are external baselines unless
  documentation ties them directly to the target paper's reported experiment.
- FAPMatcher-SG and FAPMatcher-LoFTR are integration experiments, not original
  GMatcher reproduction tracks.
- Mini/proxy metrics are useful diagnostics but are not official benchmark
  reproduction.
