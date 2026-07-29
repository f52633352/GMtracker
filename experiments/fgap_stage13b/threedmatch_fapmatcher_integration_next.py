from typing import Dict


def threedmatch_plan(classification: Dict[str, object]) -> Dict[str, object]:
    if classification["status"] == "ORIGINAL_3DMATCH_BASELINE_AVAILABLE":
        route = "ORIGINAL_BASELINE_INTEGRATION"
        next_action = "Run GeoTransformer/original graph matching smoke on local pairs, then attach full FAPMatcher with the same registration metric protocol."
        needs_approval = "none for local smoke; approval required only for downloads or LLM teacher calls"
    else:
        route = "MINI_PROXY_IMPROVEMENT_ONLY"
        next_action = "Acquire GeoTransformer/original 3DMatch code, checkpoint, official eval, and overlap labels before claiming original 3DMatch reproduction."
        needs_approval = "approval required to clone/download GeoTransformer/checkpoints/3DMatch assets"
    return {
        "route": route,
        "baseline": "GeoTransformer/original 3DMatch graph matching" if route == "ORIGINAL_BASELINE_INTEGRATION" else "3DMatch-mini proxy",
        "fapmatcher": "baseline + full FAPMatcher chain when original assets exist",
        "current_best_local_method": "FAPMatcher 3DMatch-mini proxy",
        "can_claim_original_reproduction": classification["status"] == "ORIGINAL_3DMATCH_BASELINE_AVAILABLE" and bool(classification.get("minimal_smoke_run")),
        "next_action": next_action,
        "user_approval_needed": needs_approval,
    }


def threedmatch_plan_markdown(plan: Dict[str, object]) -> str:
    return "\n".join(
        [
            "# 3DMatch Next Integration Plan",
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
