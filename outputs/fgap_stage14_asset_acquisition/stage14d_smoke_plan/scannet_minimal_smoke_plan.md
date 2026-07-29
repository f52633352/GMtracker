# ScanNet Minimal Smoke Plan

A minimal ScanNet smoke appears ready once candidate repo dependencies are installed in an isolated environment.

Proposed next command:
```powershell
python experiments\fgap_stage14\run_scannet_baseline_smoke.py --pairs outputs\fgap_stage8ij_scannet_recovery\stage8i_d_valid_pairs\selected_3pair_ids.txt --metric_convention outputs\fgap_stage8ij_scannet_recovery\stage8i_c_convention_search\best_convention.json
```
