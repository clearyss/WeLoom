from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .prompt_manager import load_prompt, render_prompt


PACKAGE_PROMPT = Path(__file__).resolve().parent / "prompts" / "chat_analysis_prompt.txt"
DEFAULT_ANALYSIS_SYSTEM = load_prompt("report.analysis_system")
ORIGINAL_DISCIPLINE_SUMMARY = load_prompt("report.original_discipline_summary")


def load_analysis_system_prompt() -> str:
    return load_prompt("report.analysis_system")


def load_original_prompt(prompt_path: Path | None = None) -> str:
    if prompt_path is not None and prompt_path.exists():
        text = prompt_path.read_text(encoding="utf-8").strip()
        if text:
            return text
    if prompt_path is not None:
        raise FileNotFoundError(f"找不到聊天分析原始提示词：{prompt_path}")
    return load_prompt("report.original_analysis")


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


def build_self_chunk_prompt(
    owner_name: str,
    contact: dict[str, Any],
    stats: dict[str, Any],
    chunk: dict[str, Any],
    transcript: str,
    original_prompt: str,
    output_char_limit: int = 1800,
) -> str:
    return render_prompt(
        "report.self_chunk",
        {
            "owner_name": owner_name,
            "output_char_limit": output_char_limit,
            "contact_json": compact_json(contact),
            "stats_json": compact_json(stats),
            "chunk_meta_json": compact_json({key: value for key, value in chunk.items() if key != "transcript"}),
            "transcript": transcript,
            "original_prompt": original_prompt,
        },
    )


def build_person_direct_prompt(
    owner_name: str,
    contact: dict[str, Any],
    stats: dict[str, Any],
    chunk: dict[str, Any],
    transcript: str,
    original_prompt: str,
) -> str:
    return render_prompt(
        "report.person_direct",
        {
            "owner_name": owner_name,
            "contact_json": compact_json(contact),
            "stats_json": compact_json(stats),
            "chunk_meta_json": compact_json({key: value for key, value in chunk.items() if key != "transcript"}),
            "transcript": transcript,
            "original_discipline_summary": load_prompt("report.original_discipline_summary"),
            "original_prompt": original_prompt,
        },
    )


def build_person_merge_prompt(
    owner_name: str,
    contact: dict[str, Any],
    stats: dict[str, Any],
    chunk_cards: list[dict[str, str]],
    original_prompt: str,
) -> str:
    cards = "\n\n".join(
        f"## {item['chunk_id']}\n\n{item['content'].strip()}" for item in chunk_cards
    )
    return render_prompt(
        "report.person_merge",
        {
            "owner_name": owner_name,
            "contact_json": compact_json(contact),
            "stats_json": compact_json(stats),
            "original_discipline_summary": load_prompt("report.original_discipline_summary"),
            "chunk_cards": cards,
        },
    )


def build_reports_merge_prompt(
    owner_name: str,
    title: str,
    reports: list[dict[str, str]],
    original_prompt: str,
) -> str:
    body = "\n\n".join(
        f"## 输入报告：{item['title']}\n\n来源：`{item['path']}`\n\n{item['content'].strip()}"
        for item in reports
    )
    coverage = "\n".join(f"- {item['title']}：`{item['path']}`" for item in reports)
    return render_prompt(
        "report.reports_merge",
        {
            "owner_name": owner_name,
            "title": title,
            "original_discipline_summary": load_prompt("report.original_discipline_summary"),
            "coverage": coverage,
            "input_reports": body,
        },
    )


def build_persona_profile_prompt(
    owner_name: str,
    title: str,
    reports: list[dict[str, str]],
    main_report: str = "",
    mode: str = "final",
) -> str:
    body = "\n\n".join(
        f"## 输入档案材料：{item['title']}\n\n来源：`{item['path']}`\n\n{item['content'].strip()}"
        for item in reports
    )
    coverage = "\n".join(f"- {item['title']}：`{item['path']}`" for item in reports)
    main_block = main_report.strip() if main_report.strip() else "未提供长期主报告。"
    return render_prompt(
        "report.persona_profile",
        {
            "owner_name": owner_name,
            "title": title,
            "mode": mode,
            "main_report": main_block,
            "coverage": coverage,
            "input_materials": body,
        },
    )
