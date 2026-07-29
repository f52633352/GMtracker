from typing import Dict


def integration_options_markdown(asset_inventory: Dict[str, object]) -> str:
    original_available = bool(asset_inventory.get("scannet_original_assets_available"))
    return f"""# FAPMatcher ScanNet Integration Options

## Option 1: Original GMatcher / QuadTree-style Baseline Available

Current asset availability: {original_available}

If available, integrate FAPMatcher as preprocessing/adaptive partitioning:

1. Run the original baseline alone on the same ScanNet pairs.
2. Build the original candidate graph.
3. Use LLM Teacher / ScanNet Student importance only to select forgetting probes.
4. Use diffusion node forgetting and edge forgetting.
5. Measure clean-vs-forgotten sensitivity from the original baseline score/distribution if accessible.
6. Partition by measured sensitivity.
7. Run the original local matcher inside partitions.
8. Aggregate local outputs.
9. Compare original baseline vs original baseline + FAPMatcher under identical protocol.

## Option 2: Only SuperGlue Available

Do not call a SuperGlue filter "FAPMatcher".

Possible route:

1. Build a candidate graph over SuperPoint/SuperGlue candidates.
2. Use SuperGlue confidence as candidate/node affinity input.
3. Run FAPMatcher's full importance -> forgetting -> sensitivity -> partition chain.
4. Use a graph/local matching module after partitioning.
5. Label this as a new SuperGlue-based integration, not original GMatcher reproduction.

## Option 3: No Suitable Baseline Available

Train or fine-tune a ScanNet-specific graph matching backbone before continuing performance claims. The frozen MOT GraphNet adapter is insufficient for original-paper-level ScanNet comparison.
"""


def integration_decision(asset_inventory: Dict[str, object], baseline_type: str) -> Dict[str, object]:
    original_ready = asset_inventory.get("asset_status") == "SCANNET_ORIGINAL_BASELINE_ASSETS_AVAILABLE"
    return {
        "original_gmatcher_quadtree_assets_ready": bool(original_ready),
        "available_baseline_type": baseline_type,
        "can_integrate_fapmatcher_into_reproduced_baseline_now": bool(original_ready and baseline_type == "official_original_reproduction"),
        "recommended_option": "Option 1" if original_ready else "Option 2 or 3",
        "reason": "Original ScanNet baseline assets are incomplete, so FAPMatcher cannot yet be applied to a reproduced original baseline.",
    }


def recommended_next_step(decision: Dict[str, object]) -> str:
    return f"""# Recommended ScanNet Next Step

Recommended option: {decision['recommended_option']}

Reason: {decision['reason']}

Immediate next work:

1. Locate or add the original ScanNet GMatcher / QuadTree-style code and checkpoint, or choose a legitimate ScanNet image-matching backbone to reproduce.
2. Reproduce that baseline on the recovered valid-pair protocol first.
3. Only then integrate FAPMatcher into that baseline pipeline.
4. Do not continue partition-only tuning on the frozen MOT GraphNet adapter for original-paper-level ScanNet claims.
"""
