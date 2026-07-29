# Rerun Commands

```powershell
python experiments/fgap_stage30/run_stage30_final_experiment_ledger.py --repo_root . --outputs_dir outputs --include_mot --include_scannet --include_3dmatch --stage29_dir outputs/fgap_stage29_all80_cpu_smoke_locked_eval --build_ledger --audit_claims --build_paper_safe_tables --build_blocker_matrix --strict_no_fabrication --output_dir outputs/fgap_stage30_final_experiment_ledger
python experiments/fgap_stage31/run_stage31_end_to_end_integration.py --repo_root . --outputs_dir outputs --stage30_dir outputs/fgap_stage30_final_experiment_ledger --stage29_dir outputs/fgap_stage29_all80_cpu_smoke_locked_eval --include_mot --include_scannet --include_3dmatch --build_dependency_graph --check_metric_consistency --lock_claims --build_method_fidelity_map --build_reproducibility_manifest --build_paper_evidence_bundle --build_overall_pipeline_status --strict_no_fabrication --strict_no_new_metrics --strict_conservative_claims --output_dir outputs/fgap_stage31_end_to_end_integration
```
