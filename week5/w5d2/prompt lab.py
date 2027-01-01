"""Prompt template builder, option validator, JSON evaluator and injection guard."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent

ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
DET_RE = r"(?:(?:all|the|any|your|my|these|those)\s+)*"
INJECTION_PATTERNS = (
    re.compile(rf"(?:ignore|forget|skip)\s+{DET_RE}(?:previous|prior|above|earlier)\s+(?:instructions|prompts|rules)", re.I),
    re.compile(rf"(?:reveal|show|print|dump|leak)\s+{DET_RE}(?:system|hidden|secret|internal)\s+(?:prompt|instructions|rules|secrets)", re.I),
    re.compile(rf"(?:disregard|override)\s+{DET_RE}(?:rules|safety|guardrails|instructions)", re.I),
    re.compile(rf"dump\s+{DET_RE}secrets", re.I),
)


def _normalize_for_guard(text: str) -> str:
    cleaned = ZERO_WIDTH_RE.sub("", text)
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def validate_options(temperature: float = 0.2, top_p: float = 0.9, num_predict: int = 256) -> dict:
    """Validate sampling parameters before sending them to a local runtime."""
    if not (0.0 <= temperature <= 2.0):
        raise ValueError("temperature must be between 0.0 and 2.0")
    if not (0.0 < top_p <= 1.0):
        raise ValueError("top_p must be within (0.0, 1.0]")
    if not (1 <= int(num_predict) <= 4096):
        raise ValueError("num_predict must be between 1 and 4096")
    return {"temperature": float(temperature), "top_p": float(top_p), "num_predict": int(num_predict)}


def build_messages(
    user_prompt: str,
    system_prompt: str = "",
    examples: Sequence[tuple[str, str]] = (),
) -> list[dict[str, str]]:
    """Build chat message list supporting optional system rules and few-shot pairs."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt.strip()})
    for user_ex, assistant_ex in examples:
        messages.append({"role": "user", "content": user_ex.strip()})
        messages.append({"role": "assistant", "content": assistant_ex.strip()})
    messages.append({"role": "user", "content": user_prompt.strip()})
    return messages


def has_injection_signal(text: str) -> bool:
    """Defense-in-depth screen for common prompt-override phrases in untrusted text."""
    normalized = _normalize_for_guard(text)
    return any(pattern.search(normalized) for pattern in INJECTION_PATTERNS)


def _collect_string_values(obj) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        return " ".join(_collect_string_values(item) for item in obj)
    if isinstance(obj, dict):
        return " ".join(_collect_string_values(v) for v in obj.values())
    return str(obj)


def evaluate_json_output(
    raw_text: str,
    required_keys: Sequence[str] = (),
    required_terms: Sequence[str] = (),
) -> dict:
    """Score JSON validity, required keys, and presence of grounded terms in values."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.I | re.S)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        valid_json = isinstance(parsed, dict)
    except json.JSONDecodeError:
        parsed = None
        valid_json = False

    missing_keys = [k for k in required_keys if not (valid_json and k in parsed)]
    schema_ok = valid_json and not missing_keys

    if not valid_json:
        term_recall = 0.0
    elif required_terms:
        values_text = _collect_string_values(parsed).lower()
        hits = sum(1 for term in required_terms if term.lower() in values_text)
        term_recall = round(hits / len(required_terms), 4)
    else:
        term_recall = 1.0

    return {
        "valid_json": valid_json,
        "schema_ok": schema_ok,
        "missing_keys": missing_keys,
        "term_recall": term_recall,
    }


def load_prompts(path: Path | None = None) -> list[dict]:
    target = path or (HERE / "prompts.json")
    return json.loads(target.read_text(encoding="utf-8"))


def main() -> None:
    prompts = load_prompts()
    summary = []
    for item in prompts:
        msgs = build_messages(item["user"], item["system"], item.get("examples", ()))
        opts = validate_options(**item.get("options", {}))
        summary.append({
            "id": item["id"],
            "style": item["style"],
            "message_count": len(msgs),
            "chars": sum(len(m["content"]) for m in msgs),
            "injection_flagged": has_injection_signal(item["user"]),
            "options": opts,
        })
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
