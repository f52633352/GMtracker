import numpy as np


def spatial_coverage(matches, keypoints0, keypoints1):
    arr = np.asarray(matches, dtype=np.int64).reshape(-1, 2) if np.asarray(matches).size else np.zeros((0, 2), dtype=np.int64)
    if len(arr) == 0:
        return {"quadrants0": 0, "quadrants1": 0, "hull_area_proxy0": 0.0, "hull_area_proxy1": 0.0}

    def quadrants(points):
        pts = np.asarray(points, dtype=np.float32)
        cx, cy = np.median(pts[:, 0]), np.median(pts[:, 1])
        q = set()
        for x, y in pts:
            q.add((int(x >= cx), int(y >= cy)))
        return len(q)

    def area_proxy(points):
        pts = np.asarray(points, dtype=np.float32)
        if len(pts) < 3:
            return 0.0
        return float((np.max(pts[:, 0]) - np.min(pts[:, 0])) * (np.max(pts[:, 1]) - np.min(pts[:, 1])))

    p0 = keypoints0[arr[:, 0]]
    p1 = keypoints1[arr[:, 1]]
    return {
        "quadrants0": quadrants(p0),
        "quadrants1": quadrants(p1),
        "hull_area_proxy0": area_proxy(p0),
        "hull_area_proxy1": area_proxy(p1),
    }
