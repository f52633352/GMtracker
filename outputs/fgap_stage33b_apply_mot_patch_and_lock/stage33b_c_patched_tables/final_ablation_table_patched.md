# final ablation table patched

Method fidelity/capability indicators from the patched ledger.

| method | LLM | Student | diffusion | edge forgetting | measured sensitivity | partition |
|---|---|---|---|---|---|---|
| baseline_full_gm_adapter | NA | NA | NA | NA | NA | NA |
| FGAP_adaptive_k_affinity_motion_union | NA | NA | NA | NA | NA | NA |
| LoFTR corrected baseline |  |  |  |  |  |  |
| FAPMatcher-LoFTR | adapter/no new API in Stage 19 | True | True | True | True | True |
| GeoTransformer CPU-smoke baseline | False | False | False | False | False | False |
| LOCAL_PROXY_ONLY | False | False | True | True | True | True |
| Locked Stage28 LLM/Student | True | True | True | True | True | True |
| Stage27 fixed LLM/Student diagnostic | True | True | True | True | True | True |
| confidence top-p | False | False | False | False | False | False |
| random pruning | False | False | False | False | False | False |
