from __future__ import annotations

import math
import re
from typing import Any, Callable

from .config import env_float, env_int
from .utils import normalize_text


REPORT_CONTEXT_TOKENS = env_int("WELOOM_REPORT_CONTEXT_TOKENS", 256000, minimum=4096)
REPORT_CONTEXT_SAFETY_TOKENS = env_int("WELOOM_REPORT_CONTEXT_SAFETY_TOKENS", 12000, minimum=0)
REPORT_CHUNK_OUTPUT_CHARS = env_int("WELOOM_REPORT_CHUNK_OUTPUT_CHARS", 1800, minimum=1)
REPORT_CHUNK_BUDGET_FULL_CHUNKS = env_int("WELOOM_REPORT_CHUNK_BUDGET_FULL_CHUNKS", 30, minimum=2)
REPORT_CHUNK_BUDGET_MAX_MULTIPLIER = env_float("WELOOM_REPORT_CHUNK_BUDGET_MAX_MULTIPLIER", 2.0, minimum=1.0)
REPORT_DYNAMIC_GROUP_MAX_ITEMS = env_int("WELOOM_REPORT_DYNAMIC_GROUP_MAX_ITEMS", 0, minimum=0)
REPORT_TOKEN_ESTIMATE_OVERHEAD = env_int("WELOOM_REPORT_TOKEN_ESTIMATE_OVERHEAD", 256, minimum=0)

CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff]")
LATIN_RE = re.compile(r"[A-Za-z0-9_+\-./]+")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_count = len(CJK_RE.findall(text))
    latin_chars = sum(len(match.group(0)) for match in LATIN_RE.finditer(text))
    other_chars = max(0, len(text) - cjk_count - latin_chars)
    return max(1, cjk_count + math.ceil(latin_chars / 4) + math.ceil(other_chars / 2) + REPORT_TOKEN_ESTIMATE_OVERHEAD)


def smooth_chunk_multiplier(chunk_count: int) -> float:
    count = max(1, int(chunk_count))
    if count >= REPORT_CHUNK_BUDGET_FULL_CHUNKS:
        return 1.0
    low_point = 2
    span = max(1, REPORT_CHUNK_BUDGET_FULL_CHUNKS - low_point)
    x = (REPORT_CHUNK_BUDGET_FULL_CHUNKS - max(low_point, count)) / span
    smooth = x * x * (3 - 2 * x)
    return 1.0 + (REPORT_CHUNK_BUDGET_MAX_MULTIPLIER - 1.0) * smooth


def dynamic_chunk_output_chars(chunk_count: int, base_chars: int = REPORT_CHUNK_OUTPUT_CHARS) -> int:
    return max(base_chars, int(round(base_chars * smooth_chunk_multiplier(chunk_count))))


def dynamic_chunk_max_tokens(base_tokens: int, chunk_count: int) -> int:
    return max(1, int(round(max(1, base_tokens) * smooth_chunk_multiplier(chunk_count))))


def prompt_token_count(prompt: str, system_prompt: str = "") -> int:
    return estimate_tokens(system_prompt) + estimate_tokens(prompt)


def context_limited_max_tokens(prompt: str, requested_max_tokens: int, system_prompt: str = "") -> int:
    requested = max(1, int(requested_max_tokens))
    available = REPORT_CONTEXT_TOKENS - REPORT_CONTEXT_SAFETY_TOKENS - prompt_token_count(prompt, system_prompt)
    if available <= 0:
        return 1
    return min(requested, available)


def prompt_fits_context(prompt: str, requested_max_tokens: int, system_prompt: str = "") -> bool:
    return prompt_token_count(prompt, system_prompt) + max(1, int(requested_max_tokens)) + REPORT_CONTEXT_SAFETY_TOKENS <= REPORT_CONTEXT_TOKENS


def pack_context_groups(
    items: list[dict[str, Any]],
    prompt_factory: Callable[[list[dict[str, Any]]], str],
    requested_max_tokens: int,
    system_prompt: str = "",
    min_group_size: int = 2,
    max_group_size: int | None = None,
) -> list[list[dict[str, Any]]]:
    if not items:
        return []
    hard_max = max_group_size if max_group_size and max_group_size > 0 else REPORT_DYNAMIC_GROUP_MAX_ITEMS
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for item in items:
        candidate = [*current, item]
        over_count = bool(hard_max and len(candidate) > hard_max)
        over_context = bool(current and not prompt_fits_context(prompt_factory(candidate), requested_max_tokens, system_prompt))
        if current and (over_count or over_context):
            groups.append(current)
            current = [item]
        else:
            current = candidate
    if current:
        groups.append(current)
    if len(groups) > 1 and len(groups[-1]) < min_group_size:
        merged = [*groups[-2], *groups[-1]]
        can_merge_count = not hard_max or len(merged) <= hard_max
        if can_merge_count and prompt_fits_context(prompt_factory(merged), requested_max_tokens, system_prompt):
            groups[-2:] = [merged]
    return groups


def fit_group_to_context(
    group: list[dict[str, Any]],
    prompt_factory: Callable[[list[dict[str, Any]]], str],
    requested_max_tokens: int,
    system_prompt: str = "",
    min_content_chars: int = 1200,
) -> list[dict[str, Any]]:
    if not group:
        return []
    if prompt_fits_context(prompt_factory(group), requested_max_tokens, system_prompt):
        return group
    fitted = [dict(item) for item in group]
    for _ in range(6):
        prompt = prompt_factory(fitted)
        if prompt_fits_context(prompt, requested_max_tokens, system_prompt):
            return fitted
        total_content_tokens = sum(estimate_tokens(str(item.get("content", ""))) for item in fitted)
        if total_content_tokens <= 0:
            return fitted
        available = REPORT_CONTEXT_TOKENS - REPORT_CONTEXT_SAFETY_TOKENS - max(1, int(requested_max_tokens))
        non_content_prompt = prompt_factory([{**item, "content": ""} for item in fitted])
        available_for_content = max(1, available - prompt_token_count(non_content_prompt, system_prompt))
        ratio = max(0.05, min(0.92, available_for_content / total_content_tokens * 0.9))
        for item in fitted:
            content = str(item.get("content", ""))
            item["content"] = normalize_text(content, max_chars=max(min_content_chars, int(len(content) * ratio)))
    return fitted
