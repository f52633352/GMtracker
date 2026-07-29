# FGAP Stage 4A-mini

Stage 4A-mini is a small controlled ScanNet/SuperGlue-style image-matching supplement.

It does not train a model, does not run a full ScanNet benchmark, and does not modify original GMTracker source files. It only audits available data and, if precomputed keypoint/descriptor `.npz` files exist, runs a small candidate-pruning comparison over at most 50 image pairs.

```powershell
python experiments\fgap_stage4\run_stage4a_scannet_mini.py `
  --search_roots . data datasets D:\coding\C `
  --max_pairs 30 `
  --max_keypoints 128 `
  --methods full_matching random_topk affinity_topk sensitivity_topk `
  --k_values 2 `
  --probe_budget_nodes 8 `
  --output_dir outputs\fgap_stage4a_scannet_mini
```

If no SuperPoint/SuperGlue-style `.npz` files are found, the runner writes a clear audit and stops without fabricating results.

## Stage 4B-mini

`run_stage4b_superglue_mini.py` creates a small local image-pair feature set with the
SuperGlue pretrained network and runs the lightweight candidate-pruning comparison.
If ScanNet assets are unavailable, it may use local images and labels the result as a
non-ScanNet smoke test.

## Stage 4C ScanNet-mini

`run_stage4c_scannet_mini.py` requires actual ScanNet-style inputs. It checks the
SuperGlue pretrained repository for bundled ScanNet sample images and
`scannet_sample_pairs_with_gt.txt`, then runs a capped SuperGlue/FGAP mini experiment.
It does not fall back to MOT images, does not train any model, and reports results as a
small controlled ScanNet-mini image-pair experiment, not a full ScanNet benchmark.

## Stage 4D Descriptor-Based ScanNet-mini

`run_stage4d_scannet_descriptor_mini.py` calls the pretrained SuperGlue repository's
`Matching` wrapper directly so that SuperPoint descriptors are saved alongside keypoints
and SuperGlue matches for the same ScanNet sample pairs. It then reruns the Stage 4 mini
FGAP comparison with descriptor cosine affinity and compares against the Stage 4C
coordinate-feature fallback.

## ScanNet-mini Paper-Metric Controlled Experiment

`run_scannet_metric_improve.py` computes SuperGlue-style ScanNet image matching metrics
on the local ScanNet-mini sample pairs: pose AUC@5/10/20, match precision, matching
score, and candidate reduction. It uses existing SuperPoint/SuperGlue outputs and
descriptor `.npz` files, does not train any model, and is not a full ScanNet benchmark.
