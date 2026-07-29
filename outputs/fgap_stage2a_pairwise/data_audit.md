# Stage 2A Data Audit

Usable labeled pairwise data found: True.
NPY files inspected: 7.
Checkpoint files found: 8.

## MOT Roots

- `D:\coding\C\MOT17\train` exists=True is_dir=True

## NPY Roots

- `npytrain_gt` exists=True is_dir=True

## Checkpoint Roots

- `experiments/moving/params` exists=True is_dir=True
- `experiments/static/params` exists=True is_dir=True

## Usable Labeled Files

- `npytrain_gt\MOT17-02-gt.npy` shape=[9881, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-04-gt.npy` shape=[42168, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-05-gt.npy` shape=[4941, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-09-gt.npy` shape=[3866, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-10-gt.npy` shape=[10741, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-11-gt.npy` shape=[7726, 521] feature_start=9 feature_dim=512
- `npytrain_gt\MOT17-13-gt.npy` shape=[10381, 521] feature_start=9 feature_dim=512

## Data Requirements

- MOT17 train sequence folders are recommended under `data/MOT17/train`.
- Labeled feature `.npy` files are required for accuracy, preferably `*-gt.npy` or equivalent arrays with frame, identity, bbox, and 512-D ReID feature columns.
- A checkpoint `params.pt` is optional for adapter smoke tests, but needed for final real-model conclusions.
