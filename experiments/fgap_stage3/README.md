# FGAP Stage 3 Aggregation

Stage 3A aggregates existing controlled FGAP outputs into paper-oriented CSV tables, claim-safety notes, a concise digest, and optional matplotlib figures.

It does not run new experiments, train models, modify original GMTracker source files, or compute official MOTChallenge benchmark results.

```bash
python experiments/fgap_stage3/make_tables.py --outputs_root outputs --output_dir outputs/fgap_stage3_tables
```

All metric tables should be described as controlled internal evaluation results.

## Stage 3B attempted all-seven extension

Stage 3B aggregates the completed Stage 2H four-sequence output with the remaining-sequence runs. It records MOT17-04 as runtime-blocked if the runtime-limited attempts did not finish, rather than fabricating metrics.

```bash
python experiments/fgap_stage3/aggregate_stage3b.py --outputs_root outputs
```

The generated all-seven summary is an attempted seven-sequence package. If MOT17-04 remains blocked, the OVERALL row is a completed-six aggregate and must be reported with that caveat.

## Stage 3C runtime profiling

Stage 3C profiles the MOT17-04 runtime bottleneck without modifying original GMTracker source. Exact mode preserves the current controlled evaluation path. Budgeted sensitivity mode is approximate and is for runtime diagnosis only.

```bash
python experiments/fgap_stage3/run_stage3c_runtime_profile.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-04 --max_frames 5 --sensitivity_mode exact --output_dir outputs/fgap_stage3c_runtime_profile
```

Do not mix budgeted-mode results with exact controlled metric claims.

## Stage 3D budgeted sensitivity validation

Stage 3D compares exact node-wise forgetting sensitivity against approximate budgeted sensitivity on paired frames. Budgeted results are approximate and must pass similarity checks before being used in any final controlled table.

```bash
python experiments/fgap_stage3/run_stage3d_budgeted_validation.py --mot_root D:/coding/C/MOT17/train --npy_root npytrain_gt --sequences MOT17-04 MOT17-09 --exact_frames_mot17_04 5 --exact_frames_mot17_09 10 --budgets 4 8 12 --enable_cache --output_dir outputs/fgap_stage3d_budgeted_validation
```

The current validation did not select a budget for final tables because candidate-set Jaccard and top-sensitivity overlap were below threshold despite high assignment agreement.
