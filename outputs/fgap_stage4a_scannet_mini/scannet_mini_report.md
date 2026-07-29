# Stage 4A-mini ScanNet Image Matching

This is a small controlled ScanNet subset experiment, not a full ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4a_scannet_mini.py --search_roots . data datasets D:\coding\C --max_pairs 30 --max_keypoints 128 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --output_dir outputs\fgap_stage4a_scannet_mini`

Original GMTracker source files modified: no.

## Data Found

- Detected roots: 0
- RGB images: 29796
- Depth maps: 0
- Pose files: 0
- Intrinsics files: 0
- Pair-list files: 0
- .npz files: 0
- keypoint/descriptor .npz files: 0

## Result

Mini experiment did not run because no usable SuperPoint/SuperGlue-style keypoint/descriptor `.npz` files were found.

Required data: `.npz` files with `keypoints0`, `keypoints1`, `descriptors0`, `descriptors1`, and preferably `matches0` or `matches` for labeled evaluation.