# Stage 7F Ablation Study Report

Label: controlled internal ablation study; not official benchmark.

Original GMTracker source files modified: no
Cases: 20

## Results

| Variant | MOT17 main metric | candidate reduction | runtime_ms | notes |
| --- | --- | --- | --- | --- |
| Full FAPMatcher | Agree 1.0000 | 0.4103 | 0.7185 | Stage 7F MOT ablation; calibrated edge/student score with patch correction |
| w/o Diffusion Forgetting | Agree 1.0000 | 0.3949 | 0.7254 | Diffusion sensitivity set to zero; student prior and patch retained |
| w/o LLM Teacher | Agree 1.0000 | 0.3460 | 0.7311 | Online/direct LLM teacher disabled; distilled student prior retained |
| w/o Student Distillation | Agree 1.0000 | 0.3583 | 0.7062 | Direct LLM teacher prior used; student prior disabled |
| w/o Patch Overlap Correction | Agree 1.0000 | 0.4206 | 0.6593 | Patch correction disabled |
| Random Pruning | Agree 1.0000 | 0.2661 | 0.6402 | Random score with same candidate pruning operator |

## Missing experiments

Missing experiment: ScanNet full-module ablation for Diffusion/Teacher/Distill/Patch on one shared split.

Missing experiment: 3DMatch full-module ablation for Diffusion/Teacher/Distill/Patch on one shared split.

The available ScanNet and 3DMatch results include full_matching, random_topk, affinity_topk, and sensitivity_topk, but they do not include LLM Teacher Prior, Student Distillation, and Patch Overlap Correction under the same module switch design.
