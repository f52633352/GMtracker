# Stage 17: Original Track Deep Search

This stage audits the local workspace for evidence of the original ScanNet and
3DMatch experimental tracks. It does not run FAPMatcher, tune methods, build
CUDA extensions, edit paper files, or modify protected GMTracker sources.

The runner writes a strict feasibility dashboard under:

`outputs/fgap_stage17_original_track_search/`

Use:

```powershell
python experiments\fgap_stage17\run_stage17_original_track_search.py `
  --repo_root . `
  --external_root external `
  --stage_outputs outputs `
  --focus_scannet `
  --focus_3dmatch `
  --skip_mot17 `
  --no_method_implementation `
  --no_fapmatcher_tuning `
  --output_dir outputs\fgap_stage17_original_track_search
```

