from typing import Dict, List


CATEGORIES = {
    "official": "Official reproduction",
    "controlled": "Controlled subset reproduction",
    "adapter": "Adapter-based proxy",
    "smoke": "Method-fidelity smoke",
    "unsafe": "Paper-table unsafe",
}


def classify_existing_results() -> List[Dict[str, object]]:
    return [
        {
            "result_group": "Stage 2 MOT pairwise / sequence / tracking controlled results",
            "paths": "outputs/fgap_stage2*",
            "dataset": "MOT17",
            "category": CATEGORIES["controlled"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": True,
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": False,
            "paper_table_safe": "context/control only",
            "reason": "Controlled MOT subset and repair/switch diagnostics, not full official MOT17 reproduction.",
        },
        {
            "result_group": "Stage 3 MOT aggregate results",
            "paths": "outputs/fgap_stage3*",
            "dataset": "MOT17",
            "category": CATEGORIES["controlled"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": True,
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": False,
            "paper_table_safe": "context/control only",
            "reason": "Aggregates controlled Stage 2/3 runs; useful for controlled comparison, not official Table I reproduction.",
        },
        {
            "result_group": "Stage 4 ScanNet-mini descriptor results",
            "paths": "outputs/fgap_stage4*",
            "dataset": "ScanNet",
            "category": CATEGORIES["adapter"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": False,
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "partial",
            "paper_table_safe": "mini-only",
            "reason": "Descriptor/SuperGlue sample-pair mini experiments, not original ScanNet graph matching reproduction.",
        },
        {
            "result_group": "Stage 6 3DMatch-mini results",
            "paths": "outputs/fgap_stage6_3dmatch_all",
            "dataset": "3DMatch",
            "category": CATEGORIES["adapter"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": False,
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": False,
            "paper_table_safe": "mini/proxy only",
            "reason": "3DMatch-mini and PIR_proxy-style evaluation, not full official 3DMatch reproduction.",
        },
        {
            "result_group": "Stage 6G 3DMatch paper-metric completion",
            "paths": "outputs/fgap_stage6g_3dmatch_paper_metrics",
            "dataset": "3DMatch",
            "category": CATEGORIES["controlled"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": False,
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "partial",
            "paper_table_safe": "mini/proxy only",
            "reason": "Uses original-style metrics where possible, but official patch/superpoint overlap labels/full benchmark are not verified.",
        },
        {
            "result_group": "Stage 7 LLM / Student / Edge / Patch results",
            "paths": "outputs/fgap_stage7*",
            "dataset": "cross-task",
            "category": CATEGORIES["smoke"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": "component-level",
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": False,
            "paper_table_safe": "ablation only",
            "reason": "Internal FAPMatcher component/ablation evidence, not original baseline reproduction.",
        },
        {
            "result_group": "Stage 8 strict ScanNet full-fidelity results",
            "paths": "outputs/fgap_stage8_strict_fidelity_scannet",
            "dataset": "ScanNet",
            "category": CATEGORIES["smoke"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": "frozen MOT GraphNet via adapter",
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "mini original-style metrics",
            "paper_table_safe": "method-fidelity small subset only",
            "reason": "Full FAPMatcher chain runs, but on ScanNet-mini with external adapter, not reproduced ScanNet baseline.",
        },
        {
            "result_group": "Stage 8I/8J metric sanity and valid-pair results",
            "paths": "outputs/fgap_stage8ij_scannet_recovery",
            "dataset": "ScanNet",
            "category": CATEGORIES["controlled"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": "SuperGlue metric utilities; FAPMatcher adapter",
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "recovered local sample protocol",
            "paper_table_safe": "strict small subset only",
            "reason": "Metric sanity recovered using SuperGlue sample pairs, but not a full ScanNet benchmark reproduction.",
        },
        {
            "result_group": "Stage 8K performance optimization",
            "paths": "outputs/fgap_stage8k_scannet_performance_optimization",
            "dataset": "ScanNet",
            "category": CATEGORIES["smoke"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": "frozen MOT GraphNet via adapter",
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "held-out mini",
            "paper_table_safe": "not improved/reportable",
            "reason": "Strict chain preserved but no held-out improvement over Stage 8J.",
        },
        {
            "result_group": "Stage 8L adapter recovery",
            "paths": "outputs/fgap_stage8l_scannet_adapter_recovery",
            "dataset": "ScanNet",
            "category": CATEGORIES["adapter"],
            "official_reproduction_conditions_met": False,
            "uses_original_code": "frozen MOT GraphNet via ScanNet adapter",
            "uses_original_full_dataset": False,
            "uses_original_eval_protocol": "held-out mini",
            "paper_table_safe": "strict mini P/MS only",
            "reason": "Adapter recovery improves P/MS on mini eval, but still not original ScanNet GMatcher reproduction and AUC remains zero.",
        },
    ]


def classification_markdown(rows: List[Dict[str, object]]) -> str:
    lines = ["# Current Result Classification", ""]
    for row in rows:
        lines.extend([f"## {row['result_group']}", ""])
        for key, value in row.items():
            if key != "result_group":
                lines.append(f"- {key}: {value}")
        lines.append("")
    return "\n".join(lines)
