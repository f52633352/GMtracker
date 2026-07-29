from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List


TERMS = [
    "overlap",
    "patch",
    "superpoint",
    "PIR",
    "correspondence",
    "corr",
    "gt_corr",
    "matching_radius",
    "registration recall",
    "inlier ratio",
]


def search_pir_assets(roots: Iterable[Path], max_hits: int = 400) -> List[Dict[str, object]]:
    hits: List[Dict[str, object]] = []
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if len(hits) >= max_hits:
                return hits
            if not path.is_file():
                continue
            lower = path.name.lower()
            matched = [term for term in TERMS if term.lower().replace(" ", "_") in lower or term.lower() in lower]
            if matched:
                hits.append({"path": str(path), "matched_terms": ";".join(matched), "kind": classify_path(path)})
                continue
            if path.suffix.lower() in {".py", ".md", ".txt", ".csv", ".json", ".jsonl", ".pkl"} and path.stat().st_size < 2_000_000:
                try:
                    text = path.read_text(encoding="utf-8", errors="ignore").lower()
                except Exception:  # noqa: BLE001
                    continue
                matched = [term for term in TERMS if term.lower() in text]
                if matched:
                    hits.append({"path": str(path), "matched_terms": ";".join(matched[:5]), "kind": classify_path(path)})
    return hits


def classify_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".py", ".sh"}:
        return "script_or_eval_utility"
    if suffix in {".pkl", ".pth", ".npz", ".npy", ".bin"}:
        return "data_or_label_candidate"
    if suffix in {".csv", ".json", ".jsonl", ".txt", ".log"}:
        return "manifest_or_metric_candidate"
    if suffix in {".md", ".rst"}:
        return "documentation"
    return "unknown"


def exact_pir_available(hits: List[Dict[str, object]]) -> bool:
    # Conservative gate: scripts/metadata with overlap fields are useful, but they are
    # not direct exact PIR labels. Exact PIR should only become true when a concrete
    # label artifact name indicates patch/superpoint overlap labels or GT node
    # correspondence labels.
    for hit in hits:
        path = str(hit["path"]).lower()
        kind = str(hit.get("kind", ""))
        if kind != "data_or_label_candidate":
            continue
        if (
            ("superpoint" in path or "patch" in path or "gt_node" in path or "gt_corr" in path)
            and ("overlap" in path or "corr" in path)
        ):
            return True
    return False


def pir_status_markdown(exact_available: bool) -> str:
    if exact_available:
        status = "Exact PIR label candidates were found and require manual verification before use."
    else:
        status = "Exact PIR labels were not confirmed locally. GeoTransformer overlap metadata/eval scripts may support label generation, but exact PIR must remain unavailable until a concrete patch/superpoint label artifact or verified generation route is established."
    return f"# PIR Label Status\n\n{status}\n"


def pir_proxy_definition() -> str:
    return "\n".join(
        [
            "# PIR Proxy Definition",
            "",
            "Exact PIR requires official patch/superpoint overlap labels. Those labels are not confirmed locally.",
            "",
            "If needed, `PIR_proxy` must be reported as a non-official proxy computed from retained candidate correspondences "
            "under the available ground-truth transform and a declared distance threshold. It must not be labeled exact PIR "
            "or official 3DMatch PIR.",
        ]
    ) + "\n"
