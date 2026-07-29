# FGAP Final Freeze Check

This package performs a read-only sanity check over completed controlled FGAP
experiment outputs and writes a freeze dashboard/report package.

It does not train models, rerun MOT/ScanNet/3DMatch experiments, or modify
original GMTracker source files.

Default command:

```powershell
python experiments\fgap_final_check\final_sanity_check.py --outputs_root outputs --output_dir outputs\fgap_final_freeze
```
