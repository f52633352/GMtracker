import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, Iterable, List

import numpy as np


class StrictLLMApprovalRequired(RuntimeError):
    pass


def _safe_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def build_compact_graph_summary(graph, max_nodes: int = 16) -> Dict[str, object]:
    """Build a compact, non-leaking graph summary for an LLM teacher.

    The summary intentionally excludes raw images, raw descriptors, GT pose,
    final metrics, and baseline assignments.
    """
    aff = np.asarray(graph.node_affinity, dtype=np.float32)
    src_degree = np.bincount(np.asarray(graph.edges0, dtype=np.int64).reshape(-1), minlength=len(graph.keypoints0))
    tgt_degree = np.bincount(np.asarray(graph.edges1, dtype=np.int64).reshape(-1), minlength=len(graph.keypoints1))
    src_top = np.argsort(-np.max(aff, axis=1), kind="mergesort")[: min(max_nodes, aff.shape[0])]
    tgt_top = np.argsort(-np.max(aff, axis=0), kind="mergesort")[: min(max_nodes, aff.shape[1])]
    return {
        "pair_id": graph.pair_id,
        "num_source_nodes": int(len(graph.keypoints0)),
        "num_target_nodes": int(len(graph.keypoints1)),
        "num_source_edges": int(len(graph.edges0)),
        "num_target_edges": int(len(graph.edges1)),
        "source_node_summaries": [
            {
                "node_id": int(i),
                "degree": int(src_degree[int(i)]),
                "best_affinity": _safe_float(np.max(aff[int(i)])),
                "affinity_entropy_proxy": _safe_float(np.std(aff[int(i)])),
            }
            for i in src_top
        ],
        "target_node_summaries": [
            {
                "node_id": int(j),
                "degree": int(tgt_degree[int(j)]),
                "best_affinity": _safe_float(np.max(aff[:, int(j)])),
                "affinity_entropy_proxy": _safe_float(np.std(aff[:, int(j)])),
            }
            for j in tgt_top
        ],
        "leakage_policy": "no_raw_images_no_raw_descriptors_no_gt_no_metrics_no_assignments",
    }


def write_jsonl(path: str, rows: Iterable[Dict[str, object]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_teacher_prompt(summary: Dict[str, object]) -> Dict[str, object]:
    prompt = {
        "pair_id": summary["pair_id"],
        "system": "You are a graph-matching risk teacher. Return JSON only.",
        "user": (
            "Given this compact ScanNet keypoint graph summary, identify source/target nodes "
            "and structural edges likely to be important or ambiguous for graph matching. "
            "Do not solve matching. Return node_importance labels, optional edge_importance "
            "labels, and a short strategy tag. Use this exact JSON schema: "
            "{\"pair_id\": str, \"node_importance\": {\"source:0\": 0.0, \"target:0\": 0.0}, "
            "\"edge_importance\": {\"source:0\": 0.0, \"target:0\": 0.0}, \"strategy\": str}. "
            "Scores must be in [0, 1]. Return at least eight node labels if available. "
            "Do not include raw descriptors, GT, metrics, or assignments.\n\n"
            + json.dumps(summary, ensure_ascii=False)
        ),
    }
    return prompt


def _read_api_key(path: str) -> str:
    if not path or not os.path.exists(path):
        raise StrictLLMApprovalRequired("STRICT_PIPELINE_BLOCKED_LLM_API_KEY_MISSING")
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read().strip()


def _estimate_cost_usd(usage: Dict[str, object], model: str) -> float:
    # Conservative default pricing estimate, intentionally over budget-safe for
    # this smoke. If model pricing changes, this estimate still prevents runaway
    # spend for compact prompts.
    prompt_tokens = float(usage.get("prompt_tokens", 0) or 0)
    completion_tokens = float(usage.get("completion_tokens", 0) or 0)
    if "gpt-4o-mini" in model:
        in_rate, out_rate = 0.00015, 0.00060
    else:
        in_rate, out_rate = 0.00500, 0.01500
    return prompt_tokens / 1000.0 * in_rate + completion_tokens / 1000.0 * out_rate


def _call_openai_chat(api_key: str, prompt: Dict[str, object], model: str) -> Dict[str, object]:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": str(prompt["system"])},
            {"role": "user", "content": str(prompt["user"])},
        ],
        "temperature": 0.0,
        "max_tokens": 700,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = exc.read().decode("utf-8", errors="replace")
        raise StrictLLMApprovalRequired(f"STRICT_PIPELINE_BLOCKED_LLM_HTTP_ERROR: {exc.code} {payload[:500]}")


def _coerce_label_dict(value) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if isinstance(value, dict):
        for k, v in value.items():
            try:
                out[str(k)] = float(np.clip(float(v), 0.0, 1.0))
            except Exception:
                continue
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                side = item.get("side", item.get("graph_side", item.get("type", "")))
                idx = item.get("node_id", item.get("edge_id", item.get("id", None)))
                score = item.get("importance", item.get("score", None))
                if side in {"source", "target"} and idx is not None and score is not None:
                    try:
                        out[f"{side}:{int(idx)}"] = float(np.clip(float(score), 0.0, 1.0))
                    except Exception:
                        continue
    return out


def parse_teacher_response(pair_id: str, raw_response: Dict[str, object]) -> Dict[str, object]:
    content = raw_response["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    node = _coerce_label_dict(parsed.get("node_importance", {}))
    edge = _coerce_label_dict(parsed.get("edge_importance", {}))
    return {
        "pair_id": str(parsed.get("pair_id", pair_id)),
        "node_importance": node,
        "edge_importance": edge,
        "strategy": str(parsed.get("strategy", "")),
        "parse_success": bool(node),
    }


def run_llm_teacher_strict(
    graph_summaries: List[Dict[str, object]],
    output_dir: str,
    api_key_file: str,
    max_cases: int,
    max_usd: float,
    allow_llm_api_call: bool = False,
) -> Dict[str, object]:
    os.makedirs(output_dir, exist_ok=True)
    selected = graph_summaries[: int(max_cases)]
    prompts = [build_teacher_prompt(s) for s in selected]
    write_jsonl(os.path.join(output_dir, "scannet_graph_summaries.jsonl"), selected)
    write_jsonl(os.path.join(output_dir, "scannet_llm_prompts.jsonl"), prompts)
    if not allow_llm_api_call:
        report = [
            "# ScanNet LLM Teacher Blocked",
            "",
            "STRICT_PIPELINE_BLOCKED_LLM_APPROVAL_REQUIRED",
            "",
            "The strict pipeline must not call the LLM API without explicit approval.",
            "No prompt was sent. Compact prompt files were written for review.",
            f"Requested max cases: {max_cases}",
            f"Requested max USD: {max_usd}",
            f"API key file configured: {api_key_file}",
        ]
        with open(os.path.join(output_dir, "scannet_student_report.md"), "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(report) + "\n")
        raise StrictLLMApprovalRequired("STRICT_PIPELINE_BLOCKED_LLM_APPROVAL_REQUIRED")
    api_key = _read_api_key(api_key_file)
    model = os.environ.get("STAGE8_LLM_MODEL", "gpt-4o-mini")
    responses = []
    parsed_rows = []
    total_cost = 0.0
    for prompt in prompts:
        started = time.perf_counter()
        raw = _call_openai_chat(api_key, prompt, model=model)
        cost = _estimate_cost_usd(raw.get("usage", {}), model)
        total_cost += cost
        if total_cost > float(max_usd):
            raise StrictLLMApprovalRequired("STRICT_PIPELINE_BLOCKED_LLM_BUDGET_EXCEEDED")
        row = {
            "pair_id": prompt["pair_id"],
            "model": model,
            "usage": raw.get("usage", {}),
            "estimated_cost_usd": cost,
            "cumulative_estimated_cost_usd": total_cost,
            "runtime_sec": time.perf_counter() - started,
            "response": raw,
        }
        responses.append(row)
        parsed = parse_teacher_response(str(prompt["pair_id"]), raw)
        parsed["estimated_cost_usd"] = cost
        parsed_rows.append(parsed)
    write_jsonl(os.path.join(output_dir, "scannet_llm_responses.jsonl"), responses)
    write_jsonl(os.path.join(output_dir, "scannet_llm_parsed.jsonl"), parsed_rows)
    parse_success_rate = sum(1 for r in parsed_rows if r.get("parse_success")) / max(1, len(parsed_rows))
    report = [
        "# ScanNet LLM Teacher Report",
        "",
        f"llm_teacher_used: True",
        f"model: {model}",
        f"cases: {len(parsed_rows)}",
        f"parse_success_rate: {parse_success_rate:.4f}",
        f"estimated_cost_usd: {total_cost:.6f}",
        "leakage_check: compact summaries only; no raw images, descriptors, GT, metrics, or assignments.",
    ]
    with open(os.path.join(output_dir, "scannet_student_report.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(report) + "\n")
    if parse_success_rate < 0.8:
        raise StrictLLMApprovalRequired("STRICT_PIPELINE_BLOCKED_LLM_PARSE_RATE_BELOW_0_8")
    return {
        "llm_teacher_used": True,
        "parse_success_rate": parse_success_rate,
        "estimated_cost_usd": total_cost,
        "parsed_rows": parsed_rows,
        "model": model,
    }
