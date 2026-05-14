from __future__ import annotations

import ast
import json
import re
from typing import Any, Iterable


FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.I | re.S)
FENCE_EDGE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class JSONExtractionError(ValueError):
    pass


def parse_json_from_text(text: str) -> Any:
    last_error: Exception | None = None
    for candidate in json_candidates(text):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError as exc:
            last_error = exc
        try:
            return ast.literal_eval(candidate)
        except (SyntaxError, ValueError) as exc:
            last_error = exc
    raise JSONExtractionError("文本中没有可解析的 JSON") from last_error


def parse_json_object_from_text(text: str) -> dict[str, Any]:
    value = parse_json_from_text(text)
    if isinstance(value, dict):
        return value
    raise JSONExtractionError("JSON 顶层不是对象")


def json_candidates(text: str) -> Iterable[str]:
    cleaned = strip_json_fences(text)
    for block in FENCED_BLOCK_RE.findall(text or ""):
        block = strip_json_fences(block)
        if block:
            yield block
    if cleaned:
        yield cleaned
    yield from balanced_json_slices(cleaned)


def strip_json_fences(text: str) -> str:
    value = (text or "").strip().lstrip("\ufeff")
    return FENCE_EDGE_RE.sub("", value).strip()


def balanced_json_slices(text: str) -> Iterable[str]:
    for start, ch in enumerate(text or ""):
        if ch not in "{[":
            continue
        stack: list[str] = []
        in_string = False
        quote = ""
        escaped = False
        for pos in range(start, len(text)):
            current = text[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == quote:
                    in_string = False
                continue
            if current in {'"', "'"}:
                in_string = True
                quote = current
                continue
            if current in "{[":
                stack.append("}" if current == "{" else "]")
                continue
            if current in "}]":
                if not stack or stack[-1] != current:
                    break
                stack.pop()
                if not stack:
                    yield text[start : pos + 1].strip()
                    break
