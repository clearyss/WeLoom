from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import AIConfig, env_float, env_int
from .contacts import ContactMemory, mask_sensitive_text, search_contacts
from .json_utils import JSONExtractionError, parse_json_object_from_text
from .llm import ChatCompletionClient
from .llm_messages import assistant_message_for_history
from .memory_tools import TOOL_SPECS
from .prompt_manager import render_prompt
from .ranking import QueryFeatures, analyze_query
from .report_store import ReportSelection, ReportStore
from .retrieval import ReplyExample, RetrievedMessage, search_messages, search_reply_examples
from .style_retrieval import style_examples
from .terms import extract_terms
from .utils import compact_json, normalize_text
from .memory_utils import (
    as_example_preview,
    clamp_int,
    contact_item_payload,
    contact_preview,
    example_key,
    memory_item_payload,
    memory_preview,
    merge_report_payloads,
    related_contact_queries,
    report_chunk_budget,
    report_hit_count,
    report_main_budget,
    report_person_budget,
    report_persona_budget,
    report_preview,
    style_item_payload,
    trim_report_payload,
)

MEMORY_AGENT_USER_TEXT_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_USER_TEXT_MAX_CHARS", 800, minimum=1)
MEMORY_AGENT_REALTIME_STYLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_REALTIME_STYLE_LIMIT", 10, minimum=1)
MEMORY_AGENT_CASUAL_STYLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_CASUAL_STYLE_LIMIT", 10, minimum=1)
MEMORY_AGENT_STYLE_REPORT_LIMIT = env_int("WELOOM_MEMORY_AGENT_STYLE_REPORT_LIMIT", 8, minimum=1)
MEMORY_AGENT_STYLE_SAMPLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_STYLE_SAMPLE_LIMIT", 12, minimum=1)
MEMORY_AGENT_CONTACT_QUERY_COUNT = env_int("WELOOM_MEMORY_AGENT_CONTACT_QUERY_COUNT", 2, minimum=1)
MEMORY_AGENT_CONTACT_RELATED_QUERY_COUNT = env_int("WELOOM_MEMORY_AGENT_CONTACT_RELATED_QUERY_COUNT", 4, minimum=1)
MEMORY_AGENT_CONTACT_SEARCH_LIMIT = env_int("WELOOM_MEMORY_AGENT_CONTACT_SEARCH_LIMIT", 5, minimum=1)
MEMORY_AGENT_CONTACT_REPORT_LIMIT = env_int("WELOOM_MEMORY_AGENT_CONTACT_REPORT_LIMIT", 8, minimum=1)
MEMORY_AGENT_CONTACT_MEMORY_LIMIT = env_int("WELOOM_MEMORY_AGENT_CONTACT_MEMORY_LIMIT", 8, minimum=1)
MEMORY_AGENT_CONTACT_STYLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_CONTACT_STYLE_LIMIT", 5, minimum=1)
MEMORY_AGENT_SELF_QUERY_COUNT = env_int("WELOOM_MEMORY_AGENT_SELF_QUERY_COUNT", 5, minimum=1)
MEMORY_AGENT_SELF_REPORT_LIMIT = env_int("WELOOM_MEMORY_AGENT_SELF_REPORT_LIMIT", 10, minimum=1)
MEMORY_AGENT_SELF_MEMORY_LIMIT = env_int("WELOOM_MEMORY_AGENT_SELF_MEMORY_LIMIT", 12, minimum=1)
MEMORY_AGENT_SELF_MIN_MEMORY_HITS = env_int("WELOOM_MEMORY_AGENT_SELF_MIN_MEMORY_HITS", 5, minimum=1)
MEMORY_AGENT_SELF_STYLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_SELF_STYLE_LIMIT", 8, minimum=1)
MEMORY_AGENT_DEFAULT_QUERY_COUNT = env_int("WELOOM_MEMORY_AGENT_DEFAULT_QUERY_COUNT", 4, minimum=1)
MEMORY_AGENT_DEFAULT_CONTACT_LIMIT = env_int("WELOOM_MEMORY_AGENT_DEFAULT_CONTACT_LIMIT", 5, minimum=1)
MEMORY_AGENT_DEFAULT_REPORT_LIMIT = env_int("WELOOM_MEMORY_AGENT_DEFAULT_REPORT_LIMIT", 8, minimum=1)
MEMORY_AGENT_DEFAULT_MEMORY_LIMIT = env_int("WELOOM_MEMORY_AGENT_DEFAULT_MEMORY_LIMIT", 10, minimum=1)
MEMORY_AGENT_DEFAULT_STYLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_DEFAULT_STYLE_LIMIT", 8, minimum=1)
MEMORY_AGENT_FOLLOWUP_CONTACT_LIMIT = env_int("WELOOM_MEMORY_AGENT_FOLLOWUP_CONTACT_LIMIT", 5, minimum=1)
MEMORY_AGENT_FOLLOWUP_ALIAS_LIMIT = env_int("WELOOM_MEMORY_AGENT_FOLLOWUP_ALIAS_LIMIT", 2, minimum=0)
MEMORY_AGENT_FOLLOWUP_REPORT_LIMIT = env_int("WELOOM_MEMORY_AGENT_FOLLOWUP_REPORT_LIMIT", 6, minimum=1)
MEMORY_AGENT_FOLLOWUP_MEMORY_LIMIT = env_int("WELOOM_MEMORY_AGENT_FOLLOWUP_MEMORY_LIMIT", 8, minimum=1)
MEMORY_AGENT_MERGED_MEMORY_LIMIT = env_int("WELOOM_MEMORY_AGENT_MERGED_MEMORY_LIMIT", 18, minimum=1)
MEMORY_AGENT_MERGED_EXAMPLE_LIMIT = env_int("WELOOM_MEMORY_AGENT_MERGED_EXAMPLE_LIMIT", 14, minimum=1)
MEMORY_AGENT_MERGED_CONTACT_LIMIT = env_int("WELOOM_MEMORY_AGENT_MERGED_CONTACT_LIMIT", 8, minimum=1)
MEMORY_AGENT_SESSION_FILTER_LIMIT = env_int("WELOOM_MEMORY_AGENT_SESSION_FILTER_LIMIT", 3, minimum=1)
MEMORY_AGENT_SESSION_FILTER_SCORE = env_float("WELOOM_MEMORY_AGENT_SESSION_FILTER_SCORE", 30.0, minimum=0.0)
MEMORY_AGENT_EXPANDED_TERM_LIMIT = env_int("WELOOM_MEMORY_AGENT_EXPANDED_TERM_LIMIT", 12, minimum=1)
MEMORY_AGENT_TOOL_DEFAULT_LIMIT = env_int("WELOOM_MEMORY_AGENT_TOOL_DEFAULT_LIMIT", 8, minimum=1)
MEMORY_AGENT_TOOL_MIN_LIMIT = env_int("WELOOM_MEMORY_AGENT_TOOL_MIN_LIMIT", 1, minimum=1)
MEMORY_AGENT_TOOL_MAX_LIMIT = env_int("WELOOM_MEMORY_AGENT_TOOL_MAX_LIMIT", 12, minimum=1)
MEMORY_AGENT_PLANNER_NOTES_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_PLANNER_NOTES_MAX_CHARS", 800, minimum=1)
MEMORY_AGENT_TOOL_QUERY_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_TOOL_QUERY_MAX_CHARS", 180, minimum=1)
MEMORY_AGENT_TOOL_ROLE_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_TOOL_ROLE_MAX_CHARS", 20, minimum=1)
MEMORY_AGENT_CONTACT_ARG_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_CONTACT_ARG_MAX_CHARS", 120, minimum=1)
MEMORY_AGENT_PLANNER_PAYLOAD_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_PLANNER_PAYLOAD_MAX_CHARS", 6000, minimum=1)
MEMORY_AGENT_EXPANDED_QUERY_MAX_CHARS = env_int("WELOOM_MEMORY_AGENT_EXPANDED_QUERY_MAX_CHARS", 180, minimum=1)
MEMORY_AGENT_SALIENT_QUERY_LIMIT = env_int("WELOOM_MEMORY_AGENT_SALIENT_QUERY_LIMIT", 6, minimum=1)

SALIENT_QUERY_SPLIT_RE = re.compile(r"[\s，。,.!！?？；;：:、/\\()\[\]【】]+|以及|或者|还是|和|与|跟|同|及")
SALIENT_QUERY_PREFIX_RE = re.compile(r"^(?:你|我|他|她|它|对方|与|和|跟|同|及|对|给|把|被|关于|有关|如果|假如)+")
SALIENT_QUERY_SUFFIX_RE = re.compile(
    r"(?:会不会|有没有|是不是|后悔|遗憾|分别|分开|断了|断开|断联|安全感|在乎|舍不得|难过|关系|吗|呢|吧|呀|啊|么|嘛|的|了)+$"
)

@dataclass(frozen=True)
class TraceStep:
    round_index: int
    tool: str
    query: str
    hit_count: int
    note: str = ""
    preview: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "轮次": self.round_index,
            "工具": self.tool,
            "查询": self.query,
            "命中数": self.hit_count,
            "说明": self.note,
            "预览": self.preview[:3],
        }


@dataclass
class MemoryContext:
    retrieved: list[RetrievedMessage] = field(default_factory=list)
    examples: list[ReplyExample | str] = field(default_factory=list)
    contacts: list[ContactMemory] = field(default_factory=list)
    report_context: dict[str, Any] | None = None
    trace: list[TraceStep] = field(default_factory=list)
    planner_notes: str = ""
    mode: str = "local"

    def trace_payload(self) -> list[dict[str, Any]]:
        return [item.as_dict() for item in self.trace]


class MemorySearchAgent:
    def __init__(
        self,
        conn: sqlite3.Connection,
        api_config: AIConfig,
        owner_name: str,
        reports_dir: Path | None = None,
    ):
        self.conn = conn
        self.api_config = api_config
        self.owner_name = owner_name
        self.reports_dir = reports_dir
        self.store = ReportStore(reports_dir, conn) if reports_dir else None
        self.context = MemoryContext()

    def gather(
        self,
        user_text: str,
        profile: dict[str, Any],
        history: list[dict[str, str]] | None = None,
    ) -> MemoryContext:
        user_text = normalize_text(user_text, max_chars=MEMORY_AGENT_USER_TEXT_MAX_CHARS)
        if not user_text:
            return self.context
        intent = analyze_query(user_text)
        if self.api_config.enable_tool_calls and self.api_config.max_tool_rounds > 0:
            self._try_model_tool_loop(user_text, profile, history or [], intent)
        if intent.is_realtime_query:
            self.context.retrieved = []
            self.context.contacts = []
            self.context.report_context = None
        if not self._has_enough_context_for_intent(intent):
            self._run_local_expansion(user_text, intent)
        self._finalize_report_context(user_text, intent)
        return self.context

    def _try_model_tool_loop(
        self,
        user_text: str,
        profile: dict[str, Any],
        history: list[dict[str, str]],
        intent: QueryFeatures,
    ) -> None:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._planner_system_prompt()},
            {"role": "user", "content": self._planner_user_prompt(user_text, profile, history, intent)},
        ]
        client = ChatCompletionClient(self.api_config)
        try:
            for round_index in range(1, self.api_config.max_tool_rounds + 1):
                data = client.create_chat_completion(
                    messages,
                    temperature=self.api_config.tool_planner_temperature,
                    max_tokens=self.api_config.tool_planner_max_tokens,
                    top_p=self.api_config.tool_planner_top_p,
                    tools=TOOL_SPECS,
                    tool_choice="auto",
                )
                message = extract_assistant_message(data)
                tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
                if not tool_calls:
                    self.context.planner_notes = normalize_text(str(message.get("content", "")), max_chars=MEMORY_AGENT_PLANNER_NOTES_MAX_CHARS) if isinstance(message, dict) else ""
                    if self.context.trace:
                        self.context.mode = "model-tools"
                    return
                messages.append(assistant_message_for_history(message))
                for call in tool_calls[: self.api_config.tool_max_calls_per_round]:
                    name, args, call_id = parse_tool_call(call)
                    output = self._execute_tool(name, args, round_index)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": name,
                            "content": compact_json(output, max_chars=self.api_config.tool_output_max_chars),
                        }
                    )
            self.context.mode = "model-tools"
        except Exception as exc:
            self._handle_model_tool_error(user_text, exc)

    def _handle_model_tool_error(self, user_text: str, exc: Exception) -> None:
        reason = type(exc).__name__
        if self.context.trace:
            self.context.mode = "model-tools-partial"
            if not self.context.planner_notes:
                self.context.planner_notes = f"模型工具规划未完成，已保留已完成检索并继续后续流程：{reason}"
            return
        self.context.trace.append(
            TraceStep(
                round_index=0,
                tool="model_tool_loop",
                query=user_text,
                hit_count=0,
                note=f"模型工具规划未完成，已切换本地多轮检索：{reason}",
            )
        )

    def _run_local_expansion(self, user_text: str, intent: QueryFeatures) -> None:
        queries = build_expanded_queries(user_text)
        round_index = max((item.round_index for item in self.context.trace), default=0) + 1
        if intent.is_realtime_query:
            self._execute_tool("search_style", {"query": user_text, "limit": MEMORY_AGENT_REALTIME_STYLE_LIMIT}, round_index)
            self.context.mode = "local-realtime" if self.context.mode == "local" else self.context.mode
            return
        if intent.is_casual_query:
            self._execute_tool("search_style", {"query": user_text, "limit": MEMORY_AGENT_CASUAL_STYLE_LIMIT}, round_index)
            self.context.mode = "local-casual" if self.context.mode == "local" else self.context.mode
            return
        if intent.is_style_query:
            self._execute_tool("search_reports", {"query": "说话风格 口头禅 回复策略 默认聊天", "limit": MEMORY_AGENT_STYLE_REPORT_LIMIT}, round_index)
            self._execute_tool("search_style", {"query": user_text, "limit": MEMORY_AGENT_STYLE_SAMPLE_LIMIT}, round_index)
            self.context.mode = "local-style" if self.context.mode == "local" else self.context.mode
            return
        if intent.is_contact_query:
            for query in queries[:MEMORY_AGENT_CONTACT_QUERY_COUNT]:
                self._execute_tool("search_contacts", {"query": query, "limit": MEMORY_AGENT_CONTACT_SEARCH_LIMIT}, round_index)
                round_index += 1
            fallback_queries = queries[:MEMORY_AGENT_CONTACT_RELATED_QUERY_COUNT] if self.context.contacts else queries[:3]
            contact_queries = related_contact_queries(self.context.contacts, fallback_queries, user_text)
            for index, query in enumerate(contact_queries[:MEMORY_AGENT_CONTACT_RELATED_QUERY_COUNT]):
                report_query = f"{query} 是谁 关系" if not analyze_query(query).is_contact_query else query
                self._execute_tool("search_reports", {"query": report_query, "limit": MEMORY_AGENT_CONTACT_REPORT_LIMIT}, round_index)
                self._execute_tool("search_memory", {"query": query, "limit": MEMORY_AGENT_CONTACT_MEMORY_LIMIT}, round_index)
                if index == 0:
                    self._execute_tool("search_style", {"query": query, "limit": MEMORY_AGENT_CONTACT_STYLE_LIMIT}, round_index)
                round_index += 1
            self.context.mode = "local-contact" if self.context.mode == "local" else self.context.mode
            return
        if intent.is_self_query:
            for query in queries[:MEMORY_AGENT_SELF_QUERY_COUNT]:
                self._execute_tool("search_reports", {"query": query, "limit": MEMORY_AGENT_SELF_REPORT_LIMIT}, round_index)
                self._execute_tool("search_memory", {"query": query, "limit": MEMORY_AGENT_SELF_MEMORY_LIMIT, "speaker_role": "self"}, round_index)
                round_index += 1
                if len(self.context.retrieved) >= MEMORY_AGENT_SELF_MIN_MEMORY_HITS:
                    break
            self._execute_tool("search_style", {"query": user_text, "limit": MEMORY_AGENT_SELF_STYLE_LIMIT}, round_index)
            self.context.mode = "local-self-memory" if self.context.mode == "local" else self.context.mode
            return
        for query in queries[:MEMORY_AGENT_DEFAULT_QUERY_COUNT]:
            self._execute_tool("search_contacts", {"query": query, "limit": MEMORY_AGENT_DEFAULT_CONTACT_LIMIT}, round_index)
            self._execute_tool("search_reports", {"query": query, "limit": MEMORY_AGENT_DEFAULT_REPORT_LIMIT}, round_index)
            self._execute_tool("search_memory", {"query": query, "limit": MEMORY_AGENT_DEFAULT_MEMORY_LIMIT}, round_index)
            self._execute_tool("search_style", {"query": query, "limit": MEMORY_AGENT_DEFAULT_STYLE_LIMIT}, round_index)
            round_index += 1
        for contact in self.context.contacts[:MEMORY_AGENT_FOLLOWUP_CONTACT_LIMIT]:
            for query in [contact.display_name, *contact.aliases[:MEMORY_AGENT_FOLLOWUP_ALIAS_LIMIT]]:
                if query:
                    self._execute_tool("search_reports", {"query": query, "limit": MEMORY_AGENT_FOLLOWUP_REPORT_LIMIT}, round_index)
                    self._execute_tool("search_memory", {"query": query, "limit": MEMORY_AGENT_FOLLOWUP_MEMORY_LIMIT}, round_index)
                    round_index += 1
        self.context.mode = "local-expanded" if self.context.mode == "local" else self.context.mode

    def _execute_tool(self, name: str, args: dict[str, Any], round_index: int) -> dict[str, Any]:
        query = normalize_text(args.get("query", ""), max_chars=MEMORY_AGENT_TOOL_QUERY_MAX_CHARS)
        limit = clamp_int(args.get("limit", MEMORY_AGENT_TOOL_DEFAULT_LIMIT), MEMORY_AGENT_TOOL_MIN_LIMIT, MEMORY_AGENT_TOOL_MAX_LIMIT)
        if not query:
            return {"error": "query 为空"}
        if name == "search_memory":
            speaker_role = normalize_text(args.get("speaker_role", "any"), max_chars=MEMORY_AGENT_TOOL_ROLE_MAX_CHARS)
            speaker_role = speaker_role if speaker_role in {"self", "other"} else None
            session_ids = self._session_filter(query, args)
            hits = search_messages(self.conn, query, limit=limit, speaker_role=speaker_role, session_ids=session_ids)
            self._merge_messages(hits)
            preview = [mask_sensitive_text(memory_preview(item, query)) for item in hits[:3]]
            payload = {"hits": len(hits), "preview": preview, "items": [memory_item_payload(item, query) for item in hits[: self.api_config.tool_result_items]]}
        elif name == "search_style":
            session_ids = self._session_filter(query, args)
            style_query = "" if analyze_query(query).is_style_query else query
            hits = search_reply_examples(self.conn, style_query, limit=limit, session_ids=session_ids)
            values: list[ReplyExample | str] = hits if hits else style_examples(self.conn, query, limit=limit)
            self._merge_examples(values)
            preview = [mask_sensitive_text(as_example_preview(item)) for item in values[:3]]
            payload = {"hits": len(values), "preview": preview, "items": [style_item_payload(item, query) for item in values[: self.api_config.tool_result_items]]}
            hit_count = len(values)
        elif name == "search_contacts":
            hits = search_contacts(self.conn, query, limit=limit)
            self._merge_contacts(hits)
            preview = [mask_sensitive_text(contact_preview(item)) for item in hits[:3]]
            payload = {"hits": len(hits), "preview": preview, "items": [contact_item_payload(item) for item in hits[: self.api_config.tool_result_items]]}
            hit_count = len(hits)
        elif name == "search_reports":
            selection = self._select_reports(query, limit)
            hit_count = report_hit_count(selection)
            self._merge_report_selection(selection)
            preview = report_preview(selection)
            self.context.trace.append(TraceStep(round_index, name, query, hit_count, "报告知识库", preview))
            return {"hits": hit_count, "preview": preview, "payload": trim_report_payload(selection.as_prompt_payload() if selection else {})}
        else:
            return {"error": f"未知工具：{name}"}
        if name == "search_memory":
            hit_count = len(hits)
        self.context.trace.append(TraceStep(round_index, name, query, hit_count, "本地索引", preview))
        return payload

    def _select_reports(self, query: str, limit: int) -> ReportSelection | None:
        if self.store is None or not self.store.available:
            return None
        intent = analyze_query(query)
        if intent.is_realtime_query or intent.is_casual_query:
            return None
        return self.store.select(
            query,
            max_person_reports=0 if intent.is_style_query or intent.is_casual_query else 3,
            main_max_chars=report_main_budget(intent),
            persona_max_chars=report_persona_budget(intent),
            person_max_chars=report_person_budget(intent),
            max_report_chunks=limit,
        )

    def _session_filter(self, query: str, args: dict[str, Any]) -> list[str] | None:
        explicit = normalize_text(args.get("contact", ""), max_chars=MEMORY_AGENT_CONTACT_ARG_MAX_CHARS)
        lookup = explicit or query
        contacts = search_contacts(self.conn, lookup, limit=MEMORY_AGENT_SESSION_FILTER_LIMIT)
        exact: list[str] = []
        for item in contacts:
            names = [item.display_name, *item.aliases]
            if explicit or item.score >= MEMORY_AGENT_SESSION_FILTER_SCORE or any(name and name in query for name in names):
                exact.append(item.session_id)
        return exact or None

    def _merge_messages(self, hits: list[RetrievedMessage]) -> None:
        seen = {item.message_id for item in self.context.retrieved}
        for item in hits:
            if item.message_id not in seen:
                self.context.retrieved.append(item)
                seen.add(item.message_id)
        self.context.retrieved = sorted(self.context.retrieved, key=lambda item: item.score, reverse=True)[:MEMORY_AGENT_MERGED_MEMORY_LIMIT]

    def _merge_examples(self, hits: list[ReplyExample | str]) -> None:
        seen = {example_key(item) for item in self.context.examples}
        for item in hits:
            key = example_key(item)
            if key not in seen:
                self.context.examples.append(item)
                seen.add(key)
        self.context.examples = self.context.examples[:MEMORY_AGENT_MERGED_EXAMPLE_LIMIT]

    def _merge_contacts(self, hits: list[ContactMemory]) -> None:
        seen = {item.session_id for item in self.context.contacts}
        for item in hits:
            if item.session_id not in seen:
                self.context.contacts.append(item)
                seen.add(item.session_id)
        self.context.contacts = sorted(self.context.contacts, key=lambda item: item.score, reverse=True)[:MEMORY_AGENT_MERGED_CONTACT_LIMIT]

    def _merge_report_selection(self, selection: ReportSelection | None) -> None:
        if selection is None:
            return
        current = self.context.report_context or {}
        self.context.report_context = merge_report_payloads(current, selection.as_prompt_payload())

    def _finalize_report_context(self, user_text: str, intent: QueryFeatures) -> None:
        if self.context.report_context is not None or self.store is None or not self.store.available:
            return
        if intent.is_realtime_query or intent.is_casual_query:
            return
        selection = self.store.select(
            user_text,
            main_max_chars=report_main_budget(intent),
            persona_max_chars=report_persona_budget(intent),
            person_max_chars=report_person_budget(intent),
            max_report_chunks=report_chunk_budget(intent),
        )
        self.context.report_context = selection.as_prompt_payload()

    def _has_enough_context(self) -> bool:
        return bool(self.context.retrieved or self.context.examples or self.context.contacts or self.context.report_context)

    def _has_enough_context_for_intent(self, intent: QueryFeatures) -> bool:
        if not self._has_enough_context():
            return False
        if intent.is_style_query:
            return bool(self.context.examples and self.context.report_context)
        if intent.is_contact_query:
            return bool(self.context.contacts or self.context.report_context)
        if intent.is_self_query or intent.is_memory_query:
            return bool(self.context.retrieved or self.context.report_context)
        if intent.is_casual_query:
            return bool(self.context.examples)
        return True

    def _planner_system_prompt(self) -> str:
        return render_prompt("memory.planner_system", {"owner_name": self.owner_name})

    def _planner_user_prompt(
        self,
        user_text: str,
        profile: dict[str, Any],
        history: list[dict[str, str]],
        intent: QueryFeatures,
    ) -> str:
        profile_hint = {
            "subject": profile.get("subject", {}),
            "style_summary": profile.get("style_summary", {}),
            "frequent_topics": profile.get("frequent_topics", [])[:12],
        }
        payload = compact_json(
            {
                "当前用户输入": user_text,
                "最近对话": history[-4:],
                "画像提示": profile_hint,
                "意图启发": {
                    "日常闲聊": intent.is_casual_query,
                    "问说话风格": intent.is_style_query,
                    "问联系人/关系": intent.is_contact_query,
                    "问本人事实": intent.is_self_query,
                    "问历史记忆": intent.is_memory_query,
                    "关键词": list(intent.terms),
                },
                "检索目标": [
                    "找出可能相关的人物、关系和长期记忆",
                    "找出原始聊天证据",
                    "找出相似回复样本以贴近说话风格",
                ],
                "工具选择规则": [
                    "日常闲聊：通常只 search_style，必要时少量 search_memory(self)。",
                    "联系人是谁/什么关系：search_contacts → search_reports(联系人名) → search_memory(联系人名)。",
                    "我喜欢/我以前/我的背景：search_reports(问题) + search_memory(speaker_role=self)。",
                    "说话风格/像我：search_reports(说话风格) + search_style。",
                ],
            },
            max_chars=MEMORY_AGENT_PLANNER_PAYLOAD_MAX_CHARS,
        )
        return render_prompt("memory.planner_user", {"planner_payload_json": payload})


def extract_assistant_message(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict):
            return message
    return {}


def parse_tool_call(call: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    call_id = str(call.get("id") or "")
    function = call.get("function") if isinstance(call, dict) else {}
    if not isinstance(function, dict):
        return "", {}, call_id
    name = str(function.get("name") or "")
    raw_args = function.get("arguments", "{}")
    try:
        args = parse_json_object_from_text(raw_args) if isinstance(raw_args, str) else raw_args
    except JSONExtractionError:
        args = {}
    return name, args if isinstance(args, dict) else {}, call_id


def build_expanded_queries(user_text: str) -> list[str]:
    out = [normalize_text(user_text, max_chars=MEMORY_AGENT_EXPANDED_QUERY_MAX_CHARS)]
    salient_terms = extract_salient_query_terms(user_text)
    if salient_terms:
        out.append(" ".join(salient_terms))
        out.extend(salient_terms)
    terms = list(extract_terms(user_text, limit=MEMORY_AGENT_EXPANDED_TERM_LIMIT).keys())
    for size in (4, 3, 2):
        combo = " ".join(terms[:size])
        if combo:
            out.append(combo)
    for term in terms:
        out.append(term)
    unique: list[str] = []
    for item in out:
        item = normalize_text(item, max_chars=MEMORY_AGENT_EXPANDED_QUERY_MAX_CHARS)
        if item and item not in unique:
            unique.append(item)
    return unique


def extract_salient_query_terms(user_text: str, limit: int = MEMORY_AGENT_SALIENT_QUERY_LIMIT) -> list[str]:
    normalized = normalize_text(user_text, max_chars=MEMORY_AGENT_EXPANDED_QUERY_MAX_CHARS)
    out: list[str] = []
    for part in SALIENT_QUERY_SPLIT_RE.split(normalized):
        value = SALIENT_QUERY_PREFIX_RE.sub("", part)
        value = SALIENT_QUERY_SUFFIX_RE.sub("", value)
        value = normalize_text(value, max_chars=16)
        if 2 <= len(value) <= 10 and value not in out:
            out.append(value)
            if len(out) >= limit:
                break
    return out
