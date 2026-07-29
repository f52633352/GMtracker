# ScanNet Mini Audit

This audit supports a small controlled ScanNet subset experiment, not a full ScanNet benchmark.

- Detected data roots: 0
- Scenes: 0
- RGB images: 29796
- Depth maps: 0
- Pose files: 0
- Intrinsics files: 0
- Pair-list files: 0
- .npz files: 0
- keypoint/descriptor .npz files: 0
- Direct mini experiment can run: false

## Missing Requirements

- SuperPoint/SuperGlue-style .npz files with keypoints0/keypoints1 and descriptors0/descriptors1

Recommended preprocessing: generate SuperPoint/SuperGlue-style `.npz` files containing `keypoints0`, `keypoints1`, `descriptors0`, `descriptors1`, and preferably `matches0` or `matches` for evaluation.