# Stage 15D Same-Pair Comparison

## SuperGlue baseline
- num_pairs: `3`
- AUC@5: `17.483098637825282`
- AUC@10: `25.408215985579307`
- AUC@20: `29.370774659456316`
- P: `48.074231177094376`
- MS: `12.760416666666666`

## LoFTR corrected
- num_pairs: `3`
- AUC@5: `47.09118156902038`
- AUC@10: `76.29768932564573`
- AUC@20: `88.14884466282287`
- P: `83.77275875197152`
- MS: `83.77275875197152`

## QuadTree/LoFTR indoor baseline
- status: `BLOCKED_RUNTIME:ModuleNotFoundError:No module named 'score_computation_cuda'`
- num_pairs: `0`
- AUC@5: `NA`
- AUC@10: `NA`
- AUC@20: `NA`
- P: `NA`
- MS: `NA`

## FAPMatcher-SG Anchor-Preserving same3
- num_pairs: `3`
- AUC@5: `0.0`
- AUC@10: `34.963686133999985`
- AUC@20: `50.815176400333314`
- P: `71.47826086956522`
- MS: `19.791666666666664`
- status: ``
- Cand.Red.Full: `0.9920857747395834`
- Cand.Red.SGMatch: `-2.7921809826793917`
- Cand.Red.Expanded: `0.5438252776002797`
- mean_anchors: `0.0`
- mean_retained_candidates: `129.66666666666666`
