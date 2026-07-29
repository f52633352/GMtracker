# Stage 6A 3DMatch Data Audit

This is a controlled 3DMatch-mini audit, not a full 3DMatch benchmark.

- Detected 3DMatch roots: 43
- Scene folders: 8
- .ply fragments: 433
- gt.log / gt.info exists: true
- Pair lists/manifests exist: true
- Feature files exist: true
- Descriptors/keypoints exist: true
- GT transformations exist: true
- Direct mini experiment can run: true
- Feature extraction would be required: false
- Recommended next stage: run descriptor-based controlled 3DMatch-mini matching

## Example Scene Structure

```json
{
  "scene": "D:\\coding\\C\\3DMatch\\7-scenes-redkitchen",
  "directories": [
    "3dmatch-registration-results"
  ],
  "files": [
    "cloud_bin_0.desc.3dmatch.bin",
    "cloud_bin_0.keypts.bin",
    "cloud_bin_0.ply",
    "cloud_bin_0.tdf.bin",
    "cloud_bin_1.desc.3dmatch.bin",
    "cloud_bin_1.keypts.bin",
    "cloud_bin_1.ply",
    "cloud_bin_1.tdf.bin",
    "cloud_bin_10.desc.3dmatch.bin",
    "cloud_bin_10.keypts.bin",
    "cloud_bin_10.ply",
    "cloud_bin_10.tdf.bin",
    "cloud_bin_11.desc.3dmatch.bin",
    "cloud_bin_11.keypts.bin",
    "cloud_bin_11.ply",
    "cloud_bin_11.tdf.bin",
    "cloud_bin_12.desc.3dmatch.bin",
    "cloud_bin_12.keypts.bin",
    "cloud_bin_12.ply",
    "cloud_bin_12.tdf.bin"
  ]
}
```

## Missing Data If Audit-Only

- .ply fragments
- gt.log / transformations
- descriptors or keypoints
- pair list