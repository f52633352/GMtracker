# Stage37B MOT17 Full-Fidelity Calibration

Stage37B calibrates the MOT17 full-fidelity controlled method on a deterministic tune split, evaluates selected global configs on held-out and all-200 splits, and classifies the trade-off.

It does not call an LLM API, install packages, edit protected GMTracker source, or claim official MOTChallenge.

Run with the Stage36B venv:

```powershell
C:/code/C/GMTracker/.venv_mot17_stage36b/Scripts/python.exe experiments/fgap_stage37b/run_stage37b_mot17_full_fidelity_calibration.py `
  --repo_root C:/code/C/GMTracker `
  --mot_root C:/code/C/MOT17/train `
  --npy_root C:/code/C/GMTracker/npytrain_gt `
  --stage33a_dir outputs/fgap_stage33a_mot17_metric_completion `
  --stage34a_dir outputs/fgap_stage34a_mot17_full_fidelity `
  --stage36b_dir outputs/fgap_stage36b_mot17_runtime_restore_and_rerun `
  --stage36c_dir outputs/fgap_stage36c_apply_mot_full_fidelity_patch `
  --validate_runtime_and_inputs `
  --build_calibration_split `
  --diagnose_stage36b_errors `
  --run_calibration_grid `
  --run_heldout_eval `
  --run_all200_eval `
  --classify_tradeoff `
  --strict_no_fabrication `
  --strict_no_new_llm_api `
  --strict_no_component_cut `
  --output_dir outputs/fgap_stage37b_mot17_full_fidelity_calibration
```

