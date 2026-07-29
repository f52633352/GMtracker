# ScanNet Original-Plan Gap

- Original intended experiment: original GMatcher/ScanNet track with original repo/checkpoint/config/eval.
- Current method: LoFTR-backed metric-aligned external baseline vs FAPMatcher-LoFTR on held-out ScanNet-mini 6 pairs.
- Metrics: AUC@5/10/20, P, MS, candidate reduction.
- Result: FAPMatcher-LoFTR improves AUC/P/MS while reducing LoFTR candidate graph by about 25%.
- Missing/why: original ScanNet/GMatcher track not found in local or external discovery; legitimate external baseline substituted by user decision.
- Usable: yes, strong metric-aligned external-baseline evidence.
- Full alignment requires official original repo/assets/checkpoint/eval.
