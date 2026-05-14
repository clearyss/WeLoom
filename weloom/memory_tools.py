from __future__ import annotations

from typing import Any

from .config import env_int


TOOL_SCHEMA_MIN_LIMIT = env_int("WELOOM_TOOL_SCHEMA_MIN_LIMIT", 1, minimum=1)
TOOL_SCHEMA_MEMORY_MAX_LIMIT = env_int("WELOOM_TOOL_SCHEMA_MEMORY_MAX_LIMIT", 12, minimum=1)
TOOL_SCHEMA_STYLE_MAX_LIMIT = env_int("WELOOM_TOOL_SCHEMA_STYLE_MAX_LIMIT", 10, minimum=1)
TOOL_SCHEMA_CONTACTS_MAX_LIMIT = env_int("WELOOM_TOOL_SCHEMA_CONTACTS_MAX_LIMIT", 8, minimum=1)
TOOL_SCHEMA_REPORTS_MAX_LIMIT = env_int("WELOOM_TOOL_SCHEMA_REPORTS_MAX_LIMIT", 10, minimum=1)


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "检索原始聊天记忆片段，适合查事件、承诺、偏好、上下文和具体说法。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要检索的中文关键词或短句"},
                    "speaker_role": {
                        "type": "string",
                        "enum": ["self", "other", "any"],
                        "description": "只查本人发言、自对方发言或不限；问“我”的事实优先 self",
                    },
                    "limit": {"type": "integer", "minimum": TOOL_SCHEMA_MIN_LIMIT, "maximum": TOOL_SCHEMA_MEMORY_MAX_LIMIT},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_style",
            "description": "检索“对方输入→星渊清梦回复”的相似对话样本，用来模仿说话方式。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "当前场景、话题或对方输入"},
                    "contact": {"type": "string", "description": "可选联系人名；有明确对象时填写以限制会话"},
                    "limit": {"type": "integer", "minimum": TOOL_SCHEMA_MIN_LIMIT, "maximum": TOOL_SCHEMA_STYLE_MAX_LIMIT},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_contacts",
            "description": "检索联系人、备注、昵称、聊天量和最近表达线索。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "联系人名称、备注、昵称或用户问题"},
                    "limit": {"type": "integer", "minimum": TOOL_SCHEMA_MIN_LIMIT, "maximum": TOOL_SCHEMA_CONTACTS_MAX_LIMIT},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_reports",
            "description": "检索长期主报告、人物报告和报告切块，适合查人物关系、长期记忆、本人事实和跨时间总结；日常闲聊不必调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "人物、事件、关系或主题关键词"},
                    "limit": {"type": "integer", "minimum": TOOL_SCHEMA_MIN_LIMIT, "maximum": TOOL_SCHEMA_REPORTS_MAX_LIMIT},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
]
