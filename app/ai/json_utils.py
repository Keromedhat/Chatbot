from __future__ import annotations

import json
import re
from typing import Any


def strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
    if text.endswith("```"):
        text = text.rsplit("```", 1)[0]
    return text.strip()


def parse_json_safe(raw: str) -> dict[str, Any] | list[Any]:
    text = strip_json_fences(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char not in "[{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[index:])
            return obj
        except json.JSONDecodeError:
            continue

    repaired = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        return {"error": "Could not parse AI response as JSON", "raw": raw[:500]}


def normalize_mcq_items(parsed: Any, limit: int) -> list[dict[str, Any]]:
    if not isinstance(parsed, list):
        raise ValueError("AI response is not a JSON list.")

    normalized: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue

        options = item.get("options")
        answer = str(item.get("answer") or item.get("correct_answer") or "").strip().upper()
        if not isinstance(options, dict) or answer not in {"A", "B", "C", "D"}:
            continue

        clean_options = {key: str(options.get(key, "")).strip() for key in ["A", "B", "C", "D"]}
        if any(not value for value in clean_options.values()):
            continue

        question = str(item.get("question", "")).strip()
        if not question:
            continue

        normalized.append({
            "question": question[:1_500],
            "topic": str(item.get("topic", "General")).strip()[:200],
            "difficulty": str(item.get("difficulty", "mixed")).strip()[:40],
            "options": clean_options,
            "answer": answer,
            "explanation": str(item.get("explanation", "")).strip()[:1_000],
            "hint": str(item.get("hint", "")).strip()[:500],
        })
        if len(normalized) >= limit:
            break

    if not normalized:
        raise ValueError("AI response did not contain valid MCQ items.")
    return normalized
