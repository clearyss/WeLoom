from __future__ import annotations

from typing import Any


def assistant_message_for_history(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    history: dict[str, Any] = {"role": role if role == "assistant" else "assistant"}
    if "content" in message:
        history["content"] = message["content"]
    else:
        history["content"] = ""
    if "reasoning_content" in message and isinstance(message["reasoning_content"], str):
        history["reasoning_content"] = message["reasoning_content"]
    if "tool_calls" in message:
        history["tool_calls"] = message["tool_calls"]
    return history
