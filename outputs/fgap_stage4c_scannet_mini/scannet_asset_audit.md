# Stage 4C ScanNet Asset Audit

This audit only checks for lightweight ScanNet-mini inputs. It does not download or validate the full ScanNet benchmark.

Command: `python experiments\fgap_stage4\run_stage4c_scannet_mini.py --superglue_root external\SuperGluePretrainedNetwork --search_roots D:\coding\C . data datasets --max_pairs 20 --max_keypoints 128 --methods full_matching random_topk affinity_topk sensitivity_topk --k_values 2 --probe_budget_nodes 8 --require_actual_scannet --output_dir outputs\fgap_stage4c_scannet_mini`

## SuperGlue Repo

- `match_pairs.py` exists: true
- CLI help works: true
- Weights present: {'superpoint': True, 'indoor': True, 'outdoor': True}

## SuperGlue ScanNet Sample Assets

- ScanNet sample image directory: `D:\coding\C\GMTracker\external\SuperGluePretrainedNetwork\assets\scannet_sample_images`
- Sample images: 30
- Sample pair list: `D:\coding\C\GMTracker\external\SuperGluePretrainedNetwork\assets\scannet_sample_pairs_with_gt.txt`
- Sample pair rows: 15
- Valid sample rows with local images: 15
- Pair list includes geometry columns: true
- Direct ScanNet-mini experiment can run: true

## Local ScanNet-Like Roots

- `D:\coding\C\ScanNetSubsetExtracted\scene0001_00`: color=20, pose=true, intrinsic=true