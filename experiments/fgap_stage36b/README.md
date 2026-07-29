# Stage 36B: MOT17 Runtime Restoration and Full-Fidelity Rerun

This stage creates an isolated local venv at `.venv_mot17_stage36b`, installs only the approved minimal Python packages, reuses existing Stage 34A LLM/Student artifacts, generates MOT17 retained-association outputs for the Stage 33A split, and recomputes controlled MOT metrics.

It does not install CUDA, conda, Git, system packages, Visual Studio/MSVC, or modify protected GMTracker source files. It does not call the LLM API.

Run from `C:/code/C/GMTracker` with the working Codex runtime Python:

```powershell
C:\Users\dumia\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe experiments/fgap_stage36b/run_stage36b_mot17_runtime_restore_and_rerun.py --repo_root C:/code/C/GMTracker --transfer_root C:/code/C --mot_root C:/code/C/MOT17/train --npy_root C:/code/C/GMTracker/npytrain_gt --stage36a_dir outputs/fgap_stage36a_mot17_full_fidelity_repair --stage34a_dir outputs/fgap_stage34a_mot17_full_fidelity --stage33a_dir outputs/fgap_stage33a_mot17_metric_completion --discover_python_runtime --create_isolated_venv --install_minimal_deps --validate_stage34a_inputs --generate_retained_associations --recompute_fresh_mot_metrics --classify_fidelity --strict_no_fabrication --strict_no_new_llm_api --output_dir outputs/fgap_stage36b_mot17_runtime_restore_and_rerun
```

