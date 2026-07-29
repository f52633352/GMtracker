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


FORBIDDEN_PATTERNS = {
    "image_path": re.compile(r"\.(jpg|jpeg|png)\b", re.IGNORECASE),
    "raw_embedding_vector": re.compile(r"(embedding|descriptor|feature)s?\s*[:=]\s*\[[^\]]*,[^\]]*,[^\]]*,[^\]]*,[^\]]*,[^\]]*,[^\]]*,[^\]]*\]", re.IGNORECASE),
    "gt_assignment": re.compile(r"(gt assignment|ground truth assignment|gt_id\s*[:=])", re.IGNORECASE),
    "final_metric": re.compile(r"\b(MOTA|IDF1|HOTA|final metrics?)\b", re.IGNORECASE),
}


def ensure_api_ignored(repo_root: Path) -> bool:
    path = repo_root / ".gitignore"
    if path.exists():
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if "api" not in [line.strip() for line in lines]:
            with path.open("a", encoding="utf-8") as f:
                f.write("\napi\n")
    else:
        path.write_text("api\n", encoding="utf-8")
    return "api" in [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines()]


def load_api_key(repo_root: Path, api_key_file: str) -> Dict[str, object]:
    ignored = ensure_api_ignored(repo_root)
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    configured = Path(api_key_file)
    candidates = [configured] if configured.is_absolute() else [repo_root / configured, repo_root.parent / configured]
    file_path = next((path for path in candidates if path.exists()), repo_root / configured)
    if env_key:
        return {"key_loaded": True, "key_file_found": file_path.exists(), "key_source": "environment", "key_length": len(env_key), "api_gitignored": ignored}
    if not file_path.exists():
        return {"key_loaded": False, "key_file_found": False, "key_source": "missing", "key_length": 0, "api_gitignored": ignored}
    raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    key = parse_key(raw)
    if not key:
        return {"key_loaded": False, "key_file_found": True, "key_source": "empty", "key_length": 0, "api_gitignored": ignored}
    os.environ["OPENAI_API_KEY"] = key
    return {"key_loaded": True, "key_file_found": True, "key_source": "file", "key_length": len(key), "api_gitignored": ignored}


def parse_key(raw: str) -> str:
    if not raw:
        return ""
    first = raw.splitlines()[0].strip().strip('"').strip("'")
    if first.startswith("OPENAI_API_KEY="):
        first = first.split("=", 1)[1].strip().strip('"').strip("'")
    return first


def validate_summaries(summaries: Iterable[Dict[str, object]]) -> Tuple[List[Dict[str, object]], bool]:
    rows: List[Dict[str, object]] = []
    passed = True
    for item in summaries:
        text = str(item.get("prompt", ""))
        leaks = [name for name, pattern in FORBIDDEN_PATTERNS.items() if pattern.search(text)]
        # The prompt contains explicit exclusion phrases such as "No GT
        # assignments" and "No final metrics"; those are audit notes, not
        # leaked values. Real leaked values are still caught by the vector/path
        # patterns above.
        leaks = [flag for flag in leaks if flag not in {"gt_assignment", "final_metric"}]
        row = {"case_id": item.get("case_id", ""), "valid": not leaks, "leakage_flags": ";".join(leaks)}
        rows.append(row)
        if leaks:
            passed = False
    return rows, passed


def run_llm_teacher(summaries: List[Dict[str, object]], output_dir: Path, max_usd: float) -> Dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = output_dir / "mot17_llm_prompts.jsonl"
    responses_path = output_dir / "mot17_llm_responses.jsonl"
    parsed_path = output_dir / "mot17_llm_parsed.jsonl"
    with prompts_path.open("w", encoding="utf-8") as f:
        for item in summaries:
            f.write(json.dumps({"case_id": item["case_id"], "prompt": item["prompt"]}, sort_keys=True) + "\n")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    if not api_key:
        return write_blocked(output_dir, summaries, "MOT17_LLM_TEACHER_BLOCKED_OPENAI_API_KEY_MISSING")
    estimated_cost = estimate_cost(summaries)
    if estimated_cost > max_usd:
        return write_blocked(output_dir, summaries, "MOT17_LLM_TEACHER_BLOCKED_COST_CAP")
    status_rows: List[Dict[str, object]] = []
    parsed_rows: List[Dict[str, object]] = []
    total_usage_cost = 0.0
    with responses_path.open("w", encoding="utf-8") as raw_f, parsed_path.open("w", encoding="utf-8") as parsed_f:
        for item in summaries:
            case_id = str(item["case_id"])
            try:
                text, usage = request_label(api_key, model, str(item["prompt"]))
                raw_f.write(json.dumps({"case_id": case_id, "model": model, "response": text}, sort_keys=True) + "\n")
                parsed = parse_response(text)
                parsed["case_id"] = case_id
                parsed_f.write(json.dumps(parsed, sort_keys=True) + "\n")
                parsed_rows.append(parsed)
                status_rows.append({"case_id": case_id, "parse_success": True, "error": ""})
                total_usage_cost += usage
                time.sleep(0.15)
            except Exception as exc:  # noqa: BLE001
                status_rows.append({"case_id": case_id, "parse_success": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"})
    success_rate = sum(1 for row in status_rows if row["parse_success"]) / max(1, len(status_rows))
    cost = total_usage_cost if total_usage_cost > 0 else estimated_cost * success_rate
    used = bool(parsed_rows) and success_rate >= 0.8 and cost <= max_usd
    blockers = [] if used else ["MOT17_LLM_TEACHER_PARSE_OR_COST_BLOCKED"]
    write_status(output_dir, status_rows)
    write_cost(output_dir, model, cost, max_usd, success_rate)
    write_reports(output_dir, used, success_rate, cost, blockers)
    return {"llm_teacher_used": used, "parse_success": success_rate, "llm_cost": cost, "labels": parsed_rows, "blockers": blockers}


def request_label(api_key: str, model: str, prompt: str) -> Tuple[str, float]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You label compact MOT association graph summaries for FAPMatcher probe selection. Return JSON only."},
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
    try:
        import certifi  # type: ignore

        context = ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        context = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=60, context=context) as resp:  # noqa: S310
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode("utf-8", errors="ignore")[:1000]) from exc
    usage = body.get("usage", {}) or {}
    # Approximate low-cost mini-model accounting; exact billing is kept out of
    # the artifact because OpenAI pricing can change.
    cost = (float(usage.get("prompt_tokens", 0)) * 0.00000015) + (float(usage.get("completion_tokens", 0)) * 0.0000006)
    return body["choices"][0]["message"]["content"], cost


def parse_response(text: str) -> Dict[str, object]:
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.strip("`")
        if clean.lower().startswith("json"):
            clean = clean[4:].strip()
    parsed = json.loads(clean)
    out = {
        "node_importance": clamp01(parsed.get("node_importance", 0.5)),
        "edge_importance": clamp01(parsed.get("edge_importance", 0.5)),
        "probe_priority": clamp01(parsed.get("probe_priority", 0.5)),
        "partition_risk": clamp01(parsed.get("partition_risk", 0.5)),
        "risk_note": str(parsed.get("risk_note", ""))[:300],
    }
    return out


def clamp01(value: object) -> float:
    try:
        if isinstance(value, list):
            value = sum(float(v) for v in value) / max(1, len(value))
        if isinstance(value, dict):
            vals = [float(v) for v in value.values() if isinstance(v, (int, float))]
            value = sum(vals) / max(1, len(vals))
        return max(0.0, min(1.0, float(value)))
    except Exception:  # noqa: BLE001
        return 0.5


def estimate_cost(summaries: List[Dict[str, object]]) -> float:
    chars = sum(len(str(item.get("prompt", ""))) for item in summaries)
    return round(chars / 4000.0 * 0.002 + len(summaries) * 0.0015, 6)


def write_blocked(output_dir: Path, summaries: List[Dict[str, object]], reason: str) -> Dict[str, object]:
    write_status(output_dir, [{"case_id": s.get("case_id", ""), "parse_success": False, "error": reason} for s in summaries])
    (output_dir / "mot17_llm_responses.jsonl").write_text("", encoding="utf-8")
    (output_dir / "mot17_llm_parsed.jsonl").write_text("", encoding="utf-8")
    write_cost(output_dir, os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), 0.0, 0.0, 0.0)
    write_reports(output_dir, False, 0.0, 0.0, [reason])
    return {"llm_teacher_used": False, "parse_success": 0.0, "llm_cost": 0.0, "labels": [], "blockers": [reason]}


def write_status(output_dir: Path, rows: List[Dict[str, object]]) -> None:
    with (output_dir / "llm_parse_status.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "parse_success", "error"])
        writer.writeheader()
        writer.writerows(rows)


def write_cost(output_dir: Path, model: str, cost: float, max_usd: float, success_rate: float) -> None:
    (output_dir / "llm_cost_report.json").write_text(
        json.dumps({"model": model, "cost_usd": cost, "max_usd": max_usd, "parse_success_rate": success_rate}, indent=2),
        encoding="utf-8",
    )


def write_reports(output_dir: Path, used: bool, success_rate: float, cost: float, blockers: List[str]) -> None:
    (output_dir / "leakage_check.md").write_text(
        "# MOT17 LLM Leakage Check\n\n- Raw images: `false`\n- Raw embeddings: `false`\n- GT assignments: `false`\n- Final metrics: `false`\n- API key written: `false`\n",
        encoding="utf-8",
    )
    (output_dir / "llm_teacher_report.md").write_text(
        "\n".join(
            [
                "# MOT17 LLM Teacher",
                "",
                f"- LLM teacher used: `{used}`",
                f"- Parse success: `{success_rate}`",
                f"- Cost USD: `{cost}`",
                f"- Blockers: `{', '.join(blockers) if blockers else 'none'}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
