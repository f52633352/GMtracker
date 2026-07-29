from typing import Dict


def scannet_plan(classification: Dict[str, object]) -> Dict[str, object]:
    if classification["status"] == "ORIGINAL_SCANNET_BASELINE_AVAILABLE":
        route = "ORIGINAL_BASELINE_INTEGRATION"
        next_action = "Run original ScanNet baseline smoke, then attach full FAPMatcher to the same candidate graph and metric protocol."
        needs_approval = "none for local smoke; approval required only for downloads or LLM teacher calls"
    else:
        route = "AVAILABLE_EXTERNAL_BASELINE_INTEGRATION"
        next_action = "Keep FAPMatcher-SG Anchor-Preserving as the strongest local ScanNet path; acquire original GMatcher/QuadTree code and checkpoint before original-reproduction claims."
        needs_approval = "approval required to clone/download original ScanNet baseline assets or checkpoints"
    return {
        "route": route,
        "baseline": "original ScanNet GMatcher/QuadTree" if route == "ORIGINAL_BASELINE_INTEGRATION" else "SuperGlue-Sanity-RecoveredConvention",
        "fapmatcher": "baseline + full FAPMatcher chain",
        "current_best_local_method": "FAPMatcher-SG Anchor-Preserving",
        "can_claim_original_reproduction": classification["status"] == "ORIGINAL_SCANNET_BASELINE_AVAILABLE" and bool(classification.get("minimal_smoke_run")),
        "next_action": next_action,
        "user_approval_needed": needs_approval,
    }


def scannet_plan_markdown(plan: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# ScanNet Next Integration Plan",
            "",
            f"- route: {plan['route']}",
            f"- baseline: {plan['baseline']}",
            f"- FAPMatcher integration: {plan['fapmatcher']}",
            f"- current best local method: {plan['current_best_local_method']}",
            f"- can claim original reproduction: {plan['can_claim_original_reproduction']}",
            f"- next action: {plan['next_action']}",
            f"- user approval needed: {plan['user_approval_needed']}",
            "",
        ]
    )
