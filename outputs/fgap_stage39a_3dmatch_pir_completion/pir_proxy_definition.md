# 3DMatch PIR Proxy Definition

Exact official PIR/overlap labels were not found or verified. `PIR_proxy` is computed as the retained correspondence inlier ratio already used by the Stage29 fresh metric adapter: `num_inliers / num_matches` under the existing inlier threshold and GT transform metric-evaluation path. It is not official PIR because it is correspondence-level retained-set inlier ratio, not official patch/superpoint overlap labeling.
