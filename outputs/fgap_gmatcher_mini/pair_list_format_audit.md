# ScanNet-mini Pair List Format Audit

Pair list: `external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt`
Image root: `external\SuperGluePretrainedNetwork\assets\scannet_sample_images`
Parsed rows: 15
Missing image paths: 0
K0/K1 3x3 and T_0to1 4x4: yes
Rotations parsed: yes
Image resize and intrinsics scaling: handled by Stage 4 / fgap_gmatcher_mini metric utilities.
Pose direction: T_0to1 parsed from pair file and used directly.
Pose error: max(error_R, error_t).
AUC: computed from pose errors when valid predicted matches exist.
P/MS: computed from actual predicted matches; no copied reference metric is valid as mini metric.
Zero/default fill policy: forbidden for valid rows.
