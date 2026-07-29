import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple


SYSTEM_INSTRUCTION = (
    "You are not solving matching. You are selecting nodes/candidates that are likely "
    "sensitive or risky. Use only the provided graph statistics. Do not invent node "
    "indices. Keep probe nodes within budget. Return strict JSON only."
)

PREDICTION_SCHEMA = {
    "case_id": "string",
    "risk_level": "low|medium|high",
    "probe_nodes_src": ["int"],
    "probe_nodes_tgt": ["int"],
    "candidate_priority_edges": [["int", "int"]],
    "recommended_strategy": "fixed_k|adaptive_k|affinity_union|motion_union|fullgm_fallback",
    "reason_codes": ["low_margin", "fragmented_component", "motion_ambiguity"],
    "short_rationale": "string",
}

JSON_OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "case_id",
        "risk_level",
        "probe_nodes_src",
        "probe_nodes_tgt",
        "candidate_priority_edges",
        "recommended_strategy",
        "reason_codes",
        "short_rationale",
    ],
    "properties": {
        "case_id": {"type": "string"},
        "risk_level": {"type": "string", "enum": ["low", "medium", "high"]},
        "probe_nodes_src": {"type": "array", "items": {"type": "integer"}},
        "probe_nodes_tgt": {"type": "array", "items": {"type": "integer"}},
        "candidate_priority_edges": {
            "type": "array",
            "items": {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "integer"}],
                "minItems": 2,
                "maxItems": 2,
            },
        },
        "recommended_strategy": {
            "type": "string",
            "enum": ["fixed_k", "adaptive_k", "affinity_union", "motion_union", "fullgm_fallback"],
        },
        "reason_codes": {"type": "array", "items": {"type": "string"}},
        "short_rationale": {"type": "string"},
    },
}

VALID_RISK = {"low", "medium", "high"}
VALID_STRATEGIES = {"fixed_k", "adaptive_k", "affinity_union", "motion_union", "fullgm_fallback"}


def build_prompt(summary: Dict[str, object], probe_budget_nodes: int) -> Dict[str, object]:
    user_payload = {
        "probe_budget_nodes": int(probe_budget_nodes),
        "output_json_schema": JSON_OUTPUT_SCHEMA,
        "graph_summary": summary,
        "constraints": [
            "Do not predict final matches.",
            "Do not use hidden labels or identities.",
            "Return only valid JSON with existing node indices.",
            "candidate_priority_edges are priorities to inspect, not assignments.",
        ],
    }
    return {
        "case_id": summary["case_id"],
        "system": SYSTEM_INSTRUCTION,
        "user": json.dumps(user_payload, sort_keys=True),
    }


def _risk_score(summary: Dict[str, object]) -> float:
    affinity = summary.get("affinity_margin_stats", summary.get("top1_top2_affinity_margin_stats", {}))
    score = summary.get("score_uncertainty_stats", summary.get("score_margin_stats", {}))
    motion = summary.get("motion_iou_stats", {})
    comp = summary.get("component_stats", {})
    value = 0.0
    value += min(2.0, float(affinity.get("low_margin_count", 0)) / max(1, int(summary.get("n_src", 1))))
    value += min(1.0, float(score.get("low_margin_count", 0)) / max(1, int(summary.get("n_src", 1))))
    value += 1.0 if int(motion.get("low_iou_count", 0)) else 0.0
    value += float(comp.get("rectangular_component_ratio", 0.0))
    value += 0.5 * float(comp.get("singleton_ratio", 0.0))
    return value


def proxy_prediction(summary: Dict[str, object], probe_budget_nodes: int, status: str) -> Dict[str, object]:
    nodes = list(summary.get("per_node_summary", []))
    ranked = sorted(
        nodes,
        key=lambda row: (
            bool(row.get("low_margin_flag", False)) or bool(row.get("motion_risk_flag", False)),
            -float(row.get("margin", 0.0)),
            int(row.get("degree_in_candidate_graph", 0)),
        ),
        reverse=True,
    )
    src: List[int] = []
    tgt: List[int] = []
    for row in ranked:
        if len(src) + len(tgt) >= int(probe_budget_nodes):
            break
        side = row.get("side")
        idx = int(row.get("node_index", -1))
        if side == "src" and idx >= 0 and idx not in src:
            src.append(idx)
        elif side == "tgt" and idx >= 0 and idx not in tgt:
            tgt.append(idx)

    n_src = int(summary.get("n_src", 0))
    n_tgt = int(summary.get("n_tgt", 0))
    candidate_edges = []
    for s in src[: max(1, min(4, len(src)))]:
        for t in range(min(2, n_tgt)):
            candidate_edges.append([int(s), int(t)])
    for t in tgt[: max(1, min(4, len(tgt)))]:
        for s in range(min(2, n_src)):
            edge = [int(s), int(t)]
            if edge not in candidate_edges:
                candidate_edges.append(edge)
    candidate_edges = candidate_edges[: max(0, int(probe_budget_nodes))]

    risk = _risk_score(summary)
    risk_level = "high" if risk >= 2.0 else "medium" if risk >= 1.0 else "low"
    comp = summary.get("component_stats", {})
    motion = summary.get("motion_iou_stats", {})
    if risk_level == "high" and float(comp.get("rectangular_component_ratio", 0.0)) > 0.75:
        strategy = "fullgm_fallback"
    elif int(motion.get("low_iou_count", 0)):
        strategy = "motion_union"
    elif float(comp.get("rectangular_component_ratio", 0.0)) > 0.25:
        strategy = "affinity_union"
    elif risk_level == "medium":
        strategy = "adaptive_k"
    else:
        strategy = "fixed_k"

    reasons = []
    if any(bool(row.get("low_margin_flag", False)) for row in nodes):
        reasons.append("low_margin")
    if float(comp.get("rectangular_component_ratio", 0.0)) > 0:
        reasons.append("fragmented_component")
    if int(motion.get("low_iou_count", 0)):
        reasons.append("motion_ambiguity")
    if not reasons:
        reasons.append("low_observed_risk")

    return {
        "case_id": summary["case_id"],
        "risk_level": risk_level,
        "probe_nodes_src": src,
        "probe_nodes_tgt": tgt,
        "candidate_priority_edges": candidate_edges,
        "recommended_strategy": strategy,
        "reason_codes": reasons,
        "short_rationale": f"Deterministic proxy fallback; status={status}.",
        "teacher_status": status,
        "llm_prediction_available": False,
    }


def _extract_json(text: str) -> Dict[str, object]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.lower().startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no_json_object_found")
    return json.loads(stripped[start : end + 1])


def validate_prediction(
    prediction: Dict[str, object],
    summary: Dict[str, object],
    probe_budget_nodes: int,
) -> Tuple[Dict[str, object], List[str]]:
    errors: List[str] = []
    out = dict(prediction)
    if out.get("case_id") != summary.get("case_id"):
        errors.append("case_id_mismatch")
        out["case_id"] = summary.get("case_id")
    if out.get("risk_level") not in VALID_RISK:
        errors.append("invalid_risk_level")
        out["risk_level"] = "medium"
    if out.get("recommended_strategy") not in VALID_STRATEGIES:
        errors.append("invalid_strategy")
        out["recommended_strategy"] = "adaptive_k"

    n_src = int(summary.get("n_src", 0))
    n_tgt = int(summary.get("n_tgt", 0))

    def clean_nodes(values: Iterable[object], upper: int, label: str) -> List[int]:
        cleaned: List[int] = []
        seq = values if isinstance(values, list) else []
        for item in seq:
            try:
                idx = int(item)
            except Exception:
                errors.append(f"{label}_non_integer")
                continue
            if 0 <= idx < upper and idx not in cleaned:
                cleaned.append(idx)
            else:
                errors.append(f"{label}_out_of_range_or_duplicate")
        return cleaned

    src = clean_nodes(out.get("probe_nodes_src", []), n_src, "src_node")
    tgt = clean_nodes(out.get("probe_nodes_tgt", []), n_tgt, "tgt_node")
    budget = int(probe_budget_nodes)
    while len(src) + len(tgt) > budget:
        if len(tgt) >= len(src) and tgt:
            tgt.pop()
        elif src:
            src.pop()
    out["probe_nodes_src"] = src
    out["probe_nodes_tgt"] = tgt

    edges = []
    edge_seq = out.get("candidate_priority_edges", [])
    if not isinstance(edge_seq, list):
        edge_seq = []
    for edge in edge_seq:
        if not isinstance(edge, list) or len(edge) != 2:
            errors.append("edge_bad_shape")
            continue
        try:
            src_idx, tgt_idx = int(edge[0]), int(edge[1])
        except Exception:
            errors.append("edge_non_integer")
            continue
        if 0 <= src_idx < n_src and 0 <= tgt_idx < n_tgt:
            pair = [src_idx, tgt_idx]
            if pair not in edges:
                edges.append(pair)
        else:
            errors.append("edge_out_of_range")
    out["candidate_priority_edges"] = edges[: max(0, budget * 2)]
    if not isinstance(out.get("reason_codes"), list):
        errors.append("invalid_reason_codes")
        out["reason_codes"] = []
    if not isinstance(out.get("short_rationale"), str):
        out["short_rationale"] = ""
    return out, errors


def load_api_key_file(path: Optional[str]) -> Dict[str, str]:
    if not path:
        return {}
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        return {}
    if text.startswith("sk-"):
        return {"OPENAI_API_KEY": text}
    out: Dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key in {"OPENAI_API_KEY", "OPENAI_BASE_URL", "LOCAL_LLM_ENDPOINT"} and value:
            out[key] = value
    return out


def _post_chat_completion(url: str, headers: Dict[str, str], payload: Dict[str, object]) -> Tuple[str, Dict[str, object], str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            body_text = exc.read().decode("utf-8", errors="replace")
        except Exception:
            body_text = ""
        raise RuntimeError(f"http_{exc.code}:{body_text[:500]}") from exc
    return body["choices"][0]["message"]["content"], dict(body.get("usage", {})), str(body.get("model", payload.get("model", "")))


def _model_candidates(model: str) -> List[str]:
    if model == "gpt-4.1-mini":
        return ["gpt-4.1-mini", "gpt-4o-mini"]
    return [model]


def call_teacher(
    summary: Dict[str, object],
    prompt: Dict[str, object],
    llm_mode: str,
    llm_model: str,
    probe_budget_nodes: int,
    api_key_file: Optional[str] = None,
    max_output_tokens: int = 500,
) -> Tuple[Optional[Dict[str, object]], Dict[str, object], List[str]]:
    if llm_mode == "dry_run":
        return None, {"status": "llm_dry_run_no_predictions"}, []

    file_config = load_api_key_file(api_key_file)
    if llm_mode == "api":
        api_key = os.environ.get("OPENAI_API_KEY") or file_config.get("OPENAI_API_KEY")
        base_url = os.environ.get("OPENAI_BASE_URL") or file_config.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        if not api_key:
            return None, {"status": "missing_api_key", "env_required": "OPENAI_API_KEY"}, []
        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    elif llm_mode == "local":
        local_url = (
            os.environ.get("LOCAL_LLM_ENDPOINT")
            or file_config.get("LOCAL_LLM_ENDPOINT")
            or os.environ.get("FGAP_LLM_LOCAL_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or file_config.get("OPENAI_BASE_URL")
        )
        if not local_url:
            return None, {"status": "missing_local_endpoint", "env_required": "LOCAL_LLM_ENDPOINT"}, []
        url = local_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        headers = {"Content-Type": "application/json"}
        local_key = os.environ.get("OPENAI_API_KEY") or file_config.get("OPENAI_API_KEY")
        if local_key:
            headers["Authorization"] = f"Bearer {local_key}"
    else:
        raise ValueError(f"Unknown llm_mode: {llm_mode}")

    raw_meta: Dict[str, object] = {"status": "not_called", "url": url, "model": llm_model}
    all_errors: List[str] = []
    for model_idx, model_name in enumerate(_model_candidates(llm_model)):
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": prompt["system"]},
                {"role": "user", "content": prompt["user"]},
            ],
            "temperature": 0,
            "max_tokens": int(max_output_tokens),
            "response_format": {"type": "json_object"},
        }
        for attempt in (1, 2):
            try:
                started = time.perf_counter()
                text, usage, response_model = _post_chat_completion(url, headers, payload)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                parsed = _extract_json(text)
                prediction, errors = validate_prediction(parsed, summary, probe_budget_nodes)
                raw_meta = {
                    "status": "ok" if not errors else "validated_with_repairs",
                    "attempt": attempt,
                    "raw_text": text,
                    "elapsed_ms": elapsed_ms,
                    "requested_model": model_name,
                    "response_model": response_model,
                    "model_fallback_used": bool(model_idx > 0),
                    "usage": usage,
                }
                prediction["teacher_status"] = raw_meta["status"]
                prediction["llm_prediction_available"] = True
                prediction["requested_model"] = model_name
                prediction["response_model"] = response_model
                return prediction, raw_meta, errors
            except (ValueError, KeyError, json.JSONDecodeError, urllib.error.URLError, RuntimeError) as exc:
                message = f"model_{model_name}_attempt_{attempt}:{type(exc).__name__}:{exc}"
                all_errors.append(message)
                if model_name == llm_model and "model" in str(exc).lower() and model_name == "gpt-4.1-mini":
                    break
    return None, {"status": "parse_failed", "errors": all_errors}, all_errors
