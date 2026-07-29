import csv
import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Sequence, Tuple


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".ppm"}
DEPTH_HINTS = ("depth", "depths")
POSE_HINTS = ("pose", "poses")
INTRINSIC_HINTS = ("intrinsic", "intrinsics", "calib", "camera")
PAIR_HINTS = ("pair", "pairs", "match", "matches")
SKIP_DIRS = {".git", "__pycache__", "outputs", "downloads", "scs-python", "deep-person-reid", "qpth"}


@dataclass
class ScanNetMiniAudit:
    search_roots: List[str]
    detected_data_roots: List[str]
    scenes: int
    rgb_images: int
    depth_maps: int
    pose_files: int
    intrinsics_files: int
    pair_list_files: int
    npz_files: int
    npz_keypoint_files: int
    direct_mini_experiment_can_run: bool
    missing_requirements: List[str]


def _norm(path: str) -> str:
    return os.path.abspath(os.path.normpath(path))


def _is_scene_dir(dirname: str) -> bool:
    name = os.path.basename(dirname).lower()
    return name.startswith("scene") or name.startswith("scannet") or "scannet" in name


def _file_type(path: str) -> str:
    lower = path.lower()
    ext = os.path.splitext(lower)[1]
    parent = os.path.basename(os.path.dirname(lower))
    if ext == ".npz":
        return "npz"
    if ext in IMAGE_EXTENSIONS:
        if any(hint in lower for hint in DEPTH_HINTS) or "depth" in parent:
            return "depth"
        return "rgb"
    if ext == ".txt":
        if any(hint in lower for hint in POSE_HINTS):
            return "pose"
        if any(hint in lower for hint in INTRINSIC_HINTS):
            return "intrinsics"
        if any(hint in lower for hint in PAIR_HINTS):
            return "pair_list"
    return "other"


def _npz_has_keypoint_style(path: str) -> bool:
    try:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
        return bool({"keypoints0", "keypoints1"}.issubset(keys) and ({"descriptors0", "descriptors1"}.issubset(keys) or {"desc0", "desc1"}.issubset(keys)))
    except Exception:
        return False


def iter_files_limited(root: str, max_depth: int = 6, max_files: int = 30000) -> Iterable[str]:
    root_abs = _norm(root)
    if not os.path.exists(root_abs):
        return
    emitted = 0
    base_depth = root_abs.rstrip(os.sep).count(os.sep)
    for cur, dirs, files in os.walk(root_abs):
        depth = cur.rstrip(os.sep).count(os.sep) - base_depth
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        if depth >= max_depth:
            dirs[:] = []
        for name in files:
            yield os.path.join(cur, name)
            emitted += 1
            if emitted >= max_files:
                return


def audit_scannet_mini(
    search_roots: Sequence[str],
    output_dir: str,
    max_depth: int = 6,
    max_files_per_root: int = 30000,
    inventory_limit: int = 5000,
) -> Tuple[ScanNetMiniAudit, List[Dict[str, object]], List[str]]:
    os.makedirs(output_dir, exist_ok=True)
    roots = []
    for root in search_roots:
        if not root:
            continue
        path = _norm(root)
        if os.path.exists(path) and path not in roots:
            roots.append(path)

    inventory: List[Dict[str, object]] = []
    detected_roots = set()
    scenes = set()
    counts = {
        "rgb": 0,
        "depth": 0,
        "pose": 0,
        "intrinsics": 0,
        "pair_list": 0,
        "npz": 0,
        "npz_keypoint": 0,
    }
    keypoint_npz: List[str] = []

    for root in roots:
        for path in iter_files_limited(root, max_depth=max_depth, max_files=max_files_per_root):
            kind = _file_type(path)
            if kind == "other":
                continue
            if "scannet" in path.lower() or os.path.splitext(path.lower())[1] == ".npz":
                detected_roots.add(root)
            for part in _norm(path).split(os.sep):
                if part.lower().startswith("scene"):
                    scenes.add(part)
            if kind in counts:
                counts[kind] += 1
            keypoint_style = False
            if kind == "npz":
                keypoint_style = _npz_has_keypoint_style(path)
                if keypoint_style:
                    counts["npz_keypoint"] += 1
                    keypoint_npz.append(path)
            if len(inventory) < inventory_limit:
                inventory.append(
                    {
                        "root": root,
                        "path": path,
                        "type": "npz_keypoint" if keypoint_style else kind,
                        "size_bytes": os.path.getsize(path) if os.path.exists(path) else "",
                    }
                )

    missing = []
    if counts["npz_keypoint"] == 0:
        missing.append("SuperPoint/SuperGlue-style .npz files with keypoints0/keypoints1 and descriptors0/descriptors1")
    can_run = counts["npz_keypoint"] > 0
    audit = ScanNetMiniAudit(
        search_roots=roots,
        detected_data_roots=sorted(detected_roots),
        scenes=len(scenes),
        rgb_images=counts["rgb"],
        depth_maps=counts["depth"],
        pose_files=counts["pose"],
        intrinsics_files=counts["intrinsics"],
        pair_list_files=counts["pair_list"],
        npz_files=counts["npz"],
        npz_keypoint_files=counts["npz_keypoint"],
        direct_mini_experiment_can_run=can_run,
        missing_requirements=missing,
    )
    return audit, inventory, keypoint_npz


def write_audit_outputs(output_dir: str, audit: ScanNetMiniAudit, inventory: Sequence[Dict[str, object]]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "scannet_mini_audit.json"), "w", encoding="utf-8") as handle:
        json.dump(asdict(audit), handle, indent=2)
    with open(os.path.join(output_dir, "file_inventory.csv"), "w", newline="", encoding="utf-8") as handle:
        columns = ["root", "path", "type", "size_bytes"]
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(inventory)
    lines = [
        "# ScanNet Mini Audit",
        "",
        "This audit supports a small controlled ScanNet subset experiment, not a full ScanNet benchmark.",
        "",
        f"- Detected data roots: {len(audit.detected_data_roots)}",
        f"- Scenes: {audit.scenes}",
        f"- RGB images: {audit.rgb_images}",
        f"- Depth maps: {audit.depth_maps}",
        f"- Pose files: {audit.pose_files}",
        f"- Intrinsics files: {audit.intrinsics_files}",
        f"- Pair-list files: {audit.pair_list_files}",
        f"- .npz files: {audit.npz_files}",
        f"- keypoint/descriptor .npz files: {audit.npz_keypoint_files}",
        f"- Direct mini experiment can run: {str(audit.direct_mini_experiment_can_run).lower()}",
        "",
    ]
    if audit.missing_requirements:
        lines.extend(["## Missing Requirements", ""])
        lines.extend(f"- {item}" for item in audit.missing_requirements)
        lines.extend(
            [
                "",
                "Recommended preprocessing: generate SuperPoint/SuperGlue-style `.npz` files containing `keypoints0`, `keypoints1`, `descriptors0`, `descriptors1`, and preferably `matches0` or `matches` for evaluation.",
            ]
        )
    with open(os.path.join(output_dir, "scannet_mini_audit.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))
