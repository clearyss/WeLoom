from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AIConfig, env_float, env_int, load_app_config
from .contacts import mask_sensitive_text, search_contacts
from .llm import ChatCompletionClient
from .memory_agent import MemoryContext, MemorySearchAgent, TraceStep
from .prompt_manager import render_prompt
from .ranking import analyze_query
from .profile import build_profile, save_profile
from .response_style import build_output_plan, completion_token_budget, sanitize_final_reply
from .report_store import ReportStore
from .retrieval import search_messages, search_reply_examples
from .style_retrieval import style_examples
from .utils import compact_json, normalize_text, read_json


APP_DEFAULTS = load_app_config()
CHAT_INPUT_MAX_CHARS = env_int("WELOOM_CHAT_INPUT_MAX_CHARS", 2000, minimum=1)
CHAT_HISTORY_MAX_MESSAGES = env_int("WELOOM_CHAT_HISTORY_MAX_MESSAGES", 8, minimum=0)
CHAT_HISTORY_PROMPT_MESSAGES = env_int("WELOOM_CHAT_HISTORY_PROMPT_MESSAGES", 6, minimum=0)
CHAT_TEMPERATURE = env_float("WELOOM_CHAT_TEMPERATURE", 0.72, minimum=0.0)
CHAT_TOP_P = env_float("WELOOM_CHAT_TOP_P", 0.9, minimum=0.0, maximum=1.0)
CHAT_PROFILE_MAX_CHARS = env_int("WELOOM_CHAT_PROFILE_MAX_CHARS", 7000, minimum=1)
CHAT_PROFILE_COMMON_LIMIT = env_int("WELOOM_CHAT_PROFILE_COMMON_LIMIT", 20, minimum=0)
CHAT_MEMORY_LINES = env_int("WELOOM_CHAT_MEMORY_LINES", 10, minimum=0)
CHAT_CONTACT_LINES = env_int("WELOOM_CHAT_CONTACT_LINES", 5, minimum=0)
CHAT_EXAMPLE_LINES = env_int("WELOOM_CHAT_EXAMPLE_LINES", 10, minimum=0)
CHAT_REPORT_PERSONA_CHARS = env_int("WELOOM_CHAT_REPORT_PERSONA_CHARS", 7600, minimum=0)
CHAT_REPORT_MAIN_CHARS = env_int("WELOOM_CHAT_REPORT_MAIN_CHARS", 5200, minimum=0)
CHAT_REPORT_PERSON_ITEMS = env_int("WELOOM_CHAT_REPORT_PERSON_ITEMS", 3, minimum=0)
CHAT_REPORT_PERSON_CHARS = env_int("WELOOM_CHAT_REPORT_PERSON_CHARS", 4200, minimum=0)
CHAT_REPORT_CHUNK_ITEMS = env_int("WELOOM_CHAT_REPORT_CHUNK_ITEMS", 8, minimum=0)
CHAT_REPORT_CHUNK_CHARS = env_int("WELOOM_CHAT_REPORT_CHUNK_CHARS", 1100, minimum=0)
CHAT_REPORT_CONTACT_ITEMS = env_int("WELOOM_CHAT_REPORT_CONTACT_ITEMS", 8, minimum=0)
CHAT_MEMORY_LINE_CHARS = env_int("WELOOM_CHAT_MEMORY_LINE_CHARS", 180, minimum=1)
CHAT_EXAMPLE_BLOCK_CHARS = env_int("WELOOM_CHAT_EXAMPLE_BLOCK_CHARS", 140, minimum=1)
CHAT_EXAMPLE_TEXT_CHARS = env_int("WELOOM_CHAT_EXAMPLE_TEXT_CHARS", 120, minimum=1)
CHAT_FALLBACK_CONTACT_LIMIT = env_int("WELOOM_CHAT_FALLBACK_CONTACT_LIMIT", 5, minimum=0)
CHAT_FALLBACK_MEMORY_LIMIT = env_int("WELOOM_CHAT_FALLBACK_MEMORY_LIMIT", 10, minimum=0)
CHAT_FALLBACK_STYLE_LIMIT = env_int("WELOOM_CHAT_FALLBACK_STYLE_LIMIT", 10, minimum=0)
CHAT_FALLBACK_DEFAULT_STYLE_LIMIT = env_int("WELOOM_CHAT_FALLBACK_DEFAULT_STYLE_LIMIT", 8, minimum=0)


@dataclass
class ChatReply:
    content: str
    trace: list[dict[str, Any]]
    mode: str


@dataclass
class PreparedChatRequest:
    user_text: str
    messages: list[dict[str, Any]]
    memory: MemoryContext
    max_tokens: int


@dataclass
class ChatRuntime:
    conn: sqlite3.Connection
    profile_path: Path
    api_config: AIConfig
    owner_name: str = APP_DEFAULTS.owner_name
    reports_dir: Path | None = None
    history: list[dict[str, str]] = field(default_factory=list)

    def load_or_create_profile(self) -> dict[str, Any]:
        if self.profile_path.exists():
            value = read_json(self.profile_path)
            if isinstance(value, dict):
                return value
        result = build_profile(self.conn, owner_name=self.owner_name)
        save_profile(self.profile_path, result.profile)
        return result.profile

    def reply(self, user_text: str) -> str:
        return self.reply_with_trace(user_text).content

    def reply_with_trace(
        self,
        user_text: str,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[], None] | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> ChatReply:
        request = self.prepare_reply(user_text, on_status=on_status)
        emit_status(on_status, "调用模型生成回复")
        client = ChatCompletionClient(self.api_config)
        if on_delta is not None:
            result = client.stream_complete(
                request.messages,
                temperature=CHAT_TEMPERATURE,
                max_tokens=request.max_tokens,
                top_p=CHAT_TOP_P,
                on_delta=on_delta,
                on_reasoning=on_reasoning,
            )
        else:
            result = client.complete(
                request.messages,
                temperature=CHAT_TEMPERATURE,
                max_tokens=request.max_tokens,
                top_p=CHAT_TOP_P,
            )
        answer = sanitize_final_reply(result.content)
        self.record_exchange(request.user_text, answer)
        return ChatReply(content=answer, trace=request.memory.trace_payload(), mode=request.memory.mode)

    def prepare_reply(
        self,
        user_text: str,
        on_status: Callable[[str], None] | None = None,
    ) -> PreparedChatRequest:
        user_text = normalize_text(user_text, max_chars=CHAT_INPUT_MAX_CHARS)
        emit_status(on_status, "加载人格画像")
        profile = self.load_or_create_profile()
        emit_status(on_status, "检索长期记忆")
        memory = MemorySearchAgent(
            self.conn,
            self.api_config,
            self.owner_name,
            self.reports_dir,
        ).gather(user_text, profile, self.history)
        if not memory.retrieved and not memory.examples and not memory.contacts and not memory.report_context:
            memory = fallback_memory_context(self.conn, self.reports_dir, user_text)
        emit_status(on_status, "组装对话上下文")
        messages = build_messages(
            profile,
            user_text,
            memory.retrieved,
            memory.examples,
            self.history,
            memory.contacts,
            memory.report_context,
            memory.trace,
            memory.planner_notes,
            self.owner_name,
        )
        return PreparedChatRequest(
            user_text=user_text,
            messages=messages,
            memory=memory,
            max_tokens=completion_token_budget(user_text),
        )

    def record_exchange(self, user_text: str, answer: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": answer})
        self.history = self.history[-CHAT_HISTORY_MAX_MESSAGES:] if CHAT_HISTORY_MAX_MESSAGES else []


def emit_status(callback: Callable[[str], None] | None, message: str) -> None:
    if callback is not None:
        callback(message)


def build_messages(
    profile: dict[str, Any],
    user_text: str,
    retrieved: list[Any],
    examples: list[Any],
    history: list[dict[str, str]] | None = None,
    contacts: list[Any] | None = None,
    report_context: dict[str, Any] | None = None,
    agent_trace: list[TraceStep] | None = None,
    planner_notes: str = "",
    owner_name: str = APP_DEFAULTS.owner_name,
) -> list[dict[str, str]]:
    system = build_system_prompt(profile, owner_name)
    context = build_context(
        retrieved,
        examples,
        contacts or [],
        report_context,
        agent_trace,
        planner_notes,
        profile,
        user_text,
    )
    user = render_prompt(
        "chat.user",
        {
            "owner_name": owner_name,
            "context_json": context,
            "user_text": user_text,
        },
    )
    messages = [{"role": "system", "content": system}]
    history_items = [] if CHAT_HISTORY_PROMPT_MESSAGES <= 0 else (history or [])[-CHAT_HISTORY_PROMPT_MESSAGES:]
    for item in history_items:
        if item.get("role") in {"user", "assistant"} and item.get("content"):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": user})
    return messages


def build_system_prompt(profile: dict[str, Any], owner_name: str = APP_DEFAULTS.owner_name) -> str:
    summary = {
        "subject": profile.get("subject", {}),
        "style_summary": profile.get("style_summary", {}),
        "style_fingerprint": profile.get("style_fingerprint", {}),
        "reply_guidelines": profile.get("reply_guidelines", []),
        "common_phrases": profile.get("common_phrases", [])[:CHAT_PROFILE_COMMON_LIMIT],
        "frequent_topics": profile.get("frequent_topics", [])[:CHAT_PROFILE_COMMON_LIMIT],
        "llm_distillation": profile.get("llm_distillation", {}),
    }
    return render_prompt(
        "chat.system",
        {
            "owner_name": owner_name,
            "profile_json": sanitize_internal_terms(compact_json(summary, max_chars=CHAT_PROFILE_MAX_CHARS)),
        },
    )


def build_context(
    retrieved: list[Any],
    examples: list[Any],
    contacts: list[Any],
    report_context: dict[str, Any] | None = None,
    agent_trace: list[TraceStep] | None = None,
    planner_notes: str = "",
    profile: dict[str, Any] | None = None,
    user_text: str = "",
) -> str:
    memory_lines = [
        mask_sensitive_text(m.as_prompt_line(max_chars=CHAT_MEMORY_LINE_CHARS)) for m in retrieved[:CHAT_MEMORY_LINES]
    ]
    contact_lines = [
        item.as_prompt_block()
        for item in contacts[:CHAT_CONTACT_LINES]
        if hasattr(item, "as_prompt_block")
    ]
    example_lines: list[str] = []
    for item in examples[:CHAT_EXAMPLE_LINES]:
        if hasattr(item, "as_prompt_block"):
            example_lines.append(mask_sensitive_text(item.as_prompt_block(max_chars=CHAT_EXAMPLE_BLOCK_CHARS)))
            continue
        text = normalize_text(item, max_chars=CHAT_EXAMPLE_TEXT_CHARS)
        if text:
            example_lines.append(f"- {mask_sensitive_text(text)}")
    payload = {
        "输出风格计划": build_output_plan(profile or {}, user_text, examples),
        "上下文使用纪律": [
            "先用相似对话校准语气，再用原始片段/报告补事实。",
            "相似对话只学句长、节奏、语气，不把样本里的当前状态当成本轮事实。",
            "日常闲聊不要主动暴露检索痕迹；问记忆时也要像自然回忆，不要说资料来源。",
            "低相关片段只能作为弱线索，不能硬编成事实。",
        ],
        "长期记忆报告": compact_report_context(report_context) if report_context else {"主报告": "未配置或未生成报告。", "命中人物报告": ["未命中具体人物报告。"]},
        "联系人/会话线索": contact_lines or ["未命中明确联系人。"],
        "相关记忆片段": memory_lines or ["未检索到强相关历史片段。"],
        "相似对话或本人表达": example_lines or ["暂无可用样本。"],
        "公开检索轨迹": [item.as_dict() for item in (agent_trace or [])] or ["未启用多轮检索轨迹。"],
        "检索规划摘要": planner_notes or "无。",
    }
    return sanitize_internal_terms(json.dumps(payload, ensure_ascii=False, indent=2))


def compact_report_context(report_context: dict[str, Any]) -> dict[str, Any]:
    return {
        "人物档案": normalize_text(report_context.get("人物档案", ""), max_chars=CHAT_REPORT_PERSONA_CHARS),
        "主报告": normalize_text(report_context.get("主报告", ""), max_chars=CHAT_REPORT_MAIN_CHARS),
        "命中人物报告": compact_report_items(report_context.get("命中人物报告"), CHAT_REPORT_PERSON_ITEMS, CHAT_REPORT_PERSON_CHARS),
        "精准命中报告切块": compact_report_items(report_context.get("精准命中报告切块"), CHAT_REPORT_CHUNK_ITEMS, CHAT_REPORT_CHUNK_CHARS),
        "命中联系人": report_context.get("命中联系人", [])[:CHAT_REPORT_CONTACT_ITEMS] if isinstance(report_context.get("命中联系人"), list) else [],
    }


def compact_report_items(value: Any, limit: int, max_chars: int) -> list[Any]:
    if not isinstance(value, list):
        return []
    out: list[Any] = []
    for item in value[:limit]:
        if isinstance(item, dict):
            copied = dict(item)
            if isinstance(copied.get("report"), str):
                copied["report"] = normalize_text(copied["report"], max_chars=max_chars)
            if isinstance(copied.get("内容"), str):
                copied["内容"] = normalize_text(copied["内容"], max_chars=max_chars)
            out.append(copied)
        elif isinstance(item, str):
            out.append(normalize_text(item, max_chars=max_chars))
    return out


def sanitize_internal_terms(text: str) -> str:
    return (
        text.replace("最高优先级", "重要")
        .replace("高优先级控制文档", "重要控制文档")
        .replace("清洗后消息", "可用消息")
    )


def load_report_context(
    conn: sqlite3.Connection,
    reports_dir: Path | None,
    user_text: str,
) -> dict[str, Any] | None:
    if reports_dir is None:
        return None
    try:
        store = ReportStore(reports_dir, conn)
        if not store.available:
            try:
                from .report_indexer import rebuild_report_knowledge

                rebuild_report_knowledge(conn, reports_dir)
                store = ReportStore(reports_dir, conn)
            except Exception:
                return None
        if not store.available:
            return None
        return store.select(user_text).as_prompt_payload()
    except Exception:
        return None


def fallback_memory_context(
    conn: sqlite3.Connection,
    reports_dir: Path | None,
    user_text: str,
) -> MemoryContext:
    intent = analyze_query(user_text)
    contacts = search_contacts(conn, user_text, limit=CHAT_FALLBACK_CONTACT_LIMIT) if intent.is_contact_query else []
    speaker_role = "self" if intent.is_self_query or intent.is_style_query else None
    retrieved = [] if intent.is_realtime_query or (intent.is_casual_query and not intent.is_self_query) else search_messages(conn, user_text, limit=CHAT_FALLBACK_MEMORY_LIMIT, speaker_role=speaker_role)
    examples = search_reply_examples(conn, user_text, limit=CHAT_FALLBACK_STYLE_LIMIT if intent.is_casual_query or intent.is_style_query else CHAT_FALLBACK_DEFAULT_STYLE_LIMIT)
    if not examples:
        examples = style_examples(conn, user_text, limit=CHAT_FALLBACK_DEFAULT_STYLE_LIMIT)
    report_context = None if intent.is_realtime_query or intent.is_casual_query else load_report_context(conn, reports_dir, user_text)
    return MemoryContext(
        retrieved=retrieved,
        examples=examples,
        contacts=contacts,
        report_context=report_context,
        trace=[
            TraceStep(
                round_index=0,
                tool="fallback",
                query=user_text,
                hit_count=len(retrieved) + len(examples) + len(contacts),
                note="兼容旧版单轮检索",
            )
        ],
        mode="fallback",
    )
