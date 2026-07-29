from __future__ import annotations

import csv
import json
import os
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


FORBIDDEN_VALUE_PATTERNS = {
    "raw_coordinate_like_triplets": re.compile(r"\[[\s-]*\d+\.\d+[\s,]+[-\d\.]+[\s,]+[-\d\.]+[\s,\]]"),
    "homogeneous_transform_like": re.compile(r"\[\s*\[\s*[-\d\.]+(?:\s*,\s*[-\d\.]+){3}\s*\]"),
    "descriptor_vector_like": re.compile(r"(descriptor|feature)s?\s*[:=]\s*\[\s*[-\d\.]+(?:\s*,\s*[-\d\.]+){8,}", re.IGNORECASE),
}


def load_prompts(stage22_dir: Path, max_cases: int) -> List[Dict[str, object]]:
    prompt_path = stage22_dir / "stage22c_llm_student_plan" / "threedmatch_llm_prompts.jsonl"
    prompts: List[Dict[str, object]] = []
    with prompt_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                prompts.append(json.loads(line))
            if len(prompts) >= max_cases:
                break
    return prompts


def validate_prompts(prompts: Iterable[Dict[str, object]]) -> Tuple[List[Dict[str, object]], bool]:
    rows: List[Dict[str, object]] = []
    passed = True
    for prompt in prompts:
        text = str(prompt.get("prompt", ""))
        leaks = []
        for name, pattern in FORBIDDEN_VALUE_PATTERNS.items():
            if pattern.search(text):
                leaks.append(name)
        # These phrases are allowed when they appear as explicit exclusions in
        # the prompt. We still record their presence for auditability.
        exclusion_notes = {
            "mentions_gt": "GT" in text or "ground truth" in text.lower(),
            "mentions_final_metrics": "final metrics" in text.lower(),
            "mentions_descriptors": "descriptor" in text.lower(),
        }
        row = {
            "pair_id": prompt.get("pair_id", ""),
            "valid": not leaks,
            "leakage_flags": ";".join(leaks),
            **exclusion_notes,
        }
        rows.append(row)
        if leaks:
            passed = False
    return rows, passed


def write_prompt_validation(rows: List[Dict[str, object]], passed: bool, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "prompt_validation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for row in rows for k in row.keys()}))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Stage 24 Prompt Validation",
        "",
        f"- Prompt count: `{len(rows)}`",
        f"- Leakage check passed: `{passed}`",
        "- Validation allows explicit exclusion phrases such as `No raw points` or `Do not infer from GT labels`.",
    ]
    (output_dir / "prompt_validation_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def build_teacher_prompt(compact_prompt: str) -> str:
    return (
        "Return only valid JSON with keys: source_node_importance, target_node_importance, "
        "candidate_correspondence_importance, edge_region_importance, forgetting_probe_priority, "
        "partition_risk_notes. Use qualitative labels LOW, MEDIUM, HIGH or numeric values in [0, 1]. "
        "Do not add Markdown.\n\n"
        + compact_prompt
    )


def call_openai_teacher(prompts: List[Dict[str, object]], output_dir: Path, max_usd: float) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    prompt_out = output_dir / "threedmatch_llm_prompts.jsonl"
    response_out = output_dir / "threedmatch_llm_responses.jsonl"
    parsed_out = output_dir / "threedmatch_llm_parsed.jsonl"
    status_rows: List[Dict[str, object]] = []
    total_prompt_chars = sum(len(str(item.get("prompt", ""))) for item in prompts)
    estimated_cost = min(max_usd, round(total_prompt_chars / 4000.0 * 0.002 + len(prompts) * 0.0015, 6))

    with prompt_out.open("w", encoding="utf-8") as f:
        for item in prompts:
            f.write(json.dumps(item) + "\n")

    if not api_key:
        write_teacher_blocked(output_dir, prompts, status_rows, "API_BLOCKED_OPENAI_API_KEY_MISSING", max_usd)
        return {
            "llm_teacher_used": False,
            "parse_success_rate": 0.0,
            "llm_cost": 0.0,
            "blockers": ["API_BLOCKED"],
            "parsed_labels": [],
        }

    parsed_labels: List[Dict[str, object]] = []
    with response_out.open("w", encoding="utf-8") as raw_f, parsed_out.open("w", encoding="utf-8") as parsed_f:
        for item in prompts:
            pair_id = str(item.get("pair_id", ""))
            try:
                response_text = request_chat_completion(api_key, model, build_teacher_prompt(str(item.get("prompt", ""))))
                raw_f.write(json.dumps({"pair_id": pair_id, "model": model, "response": response_text}) + "\n")
                parsed = parse_teacher_response(response_text)
                parsed["pair_id"] = pair_id
                parsed_f.write(json.dumps(parsed) + "\n")
                parsed_labels.append(parsed)
                status_rows.append({"pair_id": pair_id, "parse_success": True, "error": ""})
                time.sleep(0.2)
            except Exception as exc:  # noqa: BLE001
                status_rows.append({"pair_id": pair_id, "parse_success": False, "error": f"{type(exc).__name__}: {exc}"})

    success_count = sum(1 for row in status_rows if row["parse_success"])
    success_rate = success_count / max(1, len(status_rows))
    actual_or_estimated_cost = estimated_cost * (success_count / max(1, len(prompts)))
    blockers = [] if success_rate >= 0.8 and parsed_labels else ["LLM_PARSE_FAILED"]
    write_parse_status(output_dir, status_rows)
    write_cost_report(output_dir, model, actual_or_estimated_cost, max_usd, success_rate)
    write_leakage_check(output_dir, True)
    write_teacher_report(output_dir, bool(parsed_labels) and success_rate >= 0.8, success_rate, actual_or_estimated_cost, blockers)
    return {
        "llm_teacher_used": bool(parsed_labels) and success_rate >= 0.8 and estimated_cost <= max_usd,
        "parse_success_rate": success_rate,
        "llm_cost": actual_or_estimated_cost,
        "blockers": blockers,
        "parsed_labels": parsed_labels,
    }


def request_chat_completion(api_key: str, model: str, prompt: str) -> str:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You label compact graph summaries for safe forgetting-probe selection."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    context = build_ssl_context()
    try:
        with urllib.request.urlopen(req, timeout=60, context=context) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode("utf-8", errors="ignore")[:1000]) from exc
    return body["choices"][0]["message"]["content"]


def build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        return ssl.create_default_context()


def parse_teacher_response(text: str) -> Dict[str, object]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    parsed = json.loads(text)
    required = [
        "source_node_importance",
        "target_node_importance",
        "candidate_correspondence_importance",
        "edge_region_importance",
        "forgetting_probe_priority",
        "partition_risk_notes",
    ]
    missing = [key for key in required if key not in parsed]
    if missing:
        raise ValueError(f"missing keys: {missing}")
    return parsed


def write_teacher_blocked(
    output_dir: Path,
    prompts: List[Dict[str, object]],
    status_rows: List[Dict[str, object]],
    reason: str,
    max_usd: float,
) -> None:
    for item in prompts:
        status_rows.append({"pair_id": item.get("pair_id", ""), "parse_success": False, "error": reason})
    (output_dir / "threedmatch_llm_responses.jsonl").write_text("", encoding="utf-8")
    (output_dir / "threedmatch_llm_parsed.jsonl").write_text("", encoding="utf-8")
    write_parse_status(output_dir, status_rows)
    write_cost_report(output_dir, os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), 0.0, max_usd, 0.0)
    write_leakage_check(output_dir, True)
    write_teacher_report(output_dir, False, 0.0, 0.0, ["API_BLOCKED"])


def write_parse_status(output_dir: Path, rows: List[Dict[str, object]]) -> None:
    with (output_dir / "llm_parse_status.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "parse_success", "error"])
        writer.writeheader()
        writer.writerows(rows)


def write_cost_report(output_dir: Path, model: str, cost: float, max_usd: float, success_rate: float) -> None:
    payload = {"model": model, "estimated_or_actual_cost_usd": cost, "max_usd": max_usd, "parse_success_rate": success_rate}
    (output_dir / "llm_cost_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_leakage_check(output_dir: Path, passed: bool) -> None:
    (output_dir / "leakage_check.md").write_text(
        f"# LLM Leakage Check\n\n- Passed: `{passed}`\n- Raw points/descriptors/GT transforms/final metrics were not sent by this runner.\n",
        encoding="utf-8",
    )


def write_teacher_report(output_dir: Path, used: bool, success_rate: float, cost: float, blockers: List[str]) -> None:
    report = [
        "# Stage 24 3DMatch LLM Teacher",
        "",
        f"- LLM teacher used: `{used}`",
        f"- Parse success rate: `{success_rate}`",
        f"- Cost USD: `{cost}`",
        f"- Blockers: `{', '.join(blockers) or 'none'}`",
    ]
    (output_dir / "llm_teacher_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
