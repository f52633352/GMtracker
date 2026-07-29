from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class RepoCandidate:
    url: str
    repo_name: str
    owner: str
    source: str
    evidence: str
    scannet_supported: bool
    threedmatch_supported: bool
    likely_role: str


def seed_repo_candidates() -> List[RepoCandidate]:
    """Seed candidates from web-discovered paper/repo references.

    These are not automatically accepted as original tracks. The runner applies
    strict officialness and asset checks after README/config inspection.
    """
    return [
        RepoCandidate(
            url="https://github.com/jiaweihe1996/GMTracker",
            repo_name="GMTracker",
            owner="jiaweihe1996",
            source="arXiv:2303.15414 and repository page",
            evidence=(
                "The TPAMI/practical-paradigm paper states code will be available "
                "at this repository, but the public README identifies the repo as "
                "the CVPR 2021 MOT implementation."
            ),
            scannet_supported=False,
            threedmatch_supported=False,
            likely_role="LIKELY_TARGET_REPO_INCOMPLETE",
        ),
        RepoCandidate(
            url="https://github.com/Tangshitao/QuadtreeAttention",
            repo_name="QuadTreeAttention",
            owner="Tangshitao",
            source="arXiv:2201.02767 and local Stage 14/15 clone",
            evidence="QuadTree Attention reports ScanNet feature-matching results and has LoFTR-family code/checkpoints.",
            scannet_supported=True,
            threedmatch_supported=False,
            likely_role="SUPPORTING_BASELINE_REPO",
        ),
        RepoCandidate(
            url="https://github.com/zju3dv/LoFTR",
            repo_name="LoFTR",
            owner="zju3dv",
            source="LoFTR paper/repo and local Stage 15 corrected smoke",
            evidence="LoFTR is a strong ScanNet image-matching baseline, not the target GMatcher track.",
            scannet_supported=True,
            threedmatch_supported=False,
            likely_role="SUPPORTING_BASELINE_REPO",
        ),
        RepoCandidate(
            url="https://github.com/magicleap/SuperGluePretrainedNetwork",
            repo_name="SuperGluePretrainedNetwork",
            owner="magicleap",
            source="SuperGlue official repository and local Stage 8/11 metrics",
            evidence="SuperGlue provides ScanNet sample-pair evaluation utilities and baseline matches.",
            scannet_supported=True,
            threedmatch_supported=False,
            likely_role="SUPPORTING_BASELINE_REPO",
        ),
        RepoCandidate(
            url="https://github.com/qinzheng93/GeoTransformer",
            repo_name="GeoTransformer",
            owner="qinzheng93",
            source="arXiv:2308.03768 and local Stage 14 clone",
            evidence="GeoTransformer is an official 3DMatch registration baseline, not the target GMatcher code path.",
            scannet_supported=False,
            threedmatch_supported=True,
            likely_role="SUPPORTING_BASELINE_REPO",
        ),
        RepoCandidate(
            url="https://github.com/chrischoy/FCGF",
            repo_name="FCGF",
            owner="chrischoy",
            source="local Stage 14 clone and common 3DMatch baseline",
            evidence="FCGF includes 3DMatch benchmark utilities but is not the target graph-matching track.",
            scannet_supported=False,
            threedmatch_supported=True,
            likely_role="SUPPORTING_BASELINE_REPO",
        ),
    ]


def classify_officialness(row: Dict[str, object]) -> str:
    name = str(row.get("repo_name", "")).lower()
    readme = str(row.get("readme_evidence", "")).lower()
    role = str(row.get("likely_role", ""))

    if name == "gmtracker":
        if ("scannet" in readme or "3dmatch" in readme) and ("checkpoint" in readme or "pretrained" in readme):
            return "OFFICIAL_TARGET_REPO"
        return "LIKELY_TARGET_REPO"
    if role == "SUPPORTING_BASELINE_REPO":
        return "SUPPORTING_BASELINE_REPO"
    if any(tok in readme for tok in ["pose_auc", "pir", "fmr", "rre", "rte"]):
        return "METRIC_UTILITY_ONLY"
    return "NOT_RELEVANT"

