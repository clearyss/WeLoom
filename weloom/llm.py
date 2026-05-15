from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

from .config import AIConfig
from .utils import redact_secret


@dataclass
class LLMResult:
    content: str
    raw: dict[str, Any]


class LLMError(RuntimeError):
    pass


class ChatCompletionClient:
    def __init__(self, config: AIConfig):
        self.config = config

    def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResult:
        last_data: dict[str, Any] | None = None
        temperature = self.config.default_temperature if temperature is None else temperature
        max_tokens = self.config.default_max_tokens if max_tokens is None else max_tokens
        top_p = self.config.default_top_p if top_p is None else top_p
        last_budget = max_tokens
        for budget in completion_retry_budgets(max_tokens, self.config.retry_token_floors, self.config.retry_max_tokens):
            last_budget = budget
            data = self.create_chat_completion(messages, temperature, budget, top_p, response_format=response_format)
            last_data = data
            content = extract_content(data, allow_reasoning_content=self.allow_reasoning_content_fallback())
            if content:
                return LLMResult(content=content, raw=data)
            continue
        reason = extract_finish_reason(last_data or {})
        if reason == "length":
            raise LLMError(f"API 输出为空且触发长度截断，已自动提高 max_tokens 至 {last_budget} 后仍未返回正文")
        raise LLMError("API 返回中没有 message.content")

    def stream_complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        response_format: dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[], None] | None = None,
    ) -> LLMResult:
        last_data: dict[str, Any] | None = None
        temperature = self.config.default_temperature if temperature is None else temperature
        max_tokens = self.config.default_max_tokens if max_tokens is None else max_tokens
        top_p = self.config.default_top_p if top_p is None else top_p
        last_budget = max_tokens
        for budget in completion_retry_budgets(max_tokens, self.config.retry_token_floors, self.config.retry_max_tokens):
            last_budget = budget
            fragments: list[str] = []

            def capture(delta: str) -> None:
                fragments.append(delta)
                if on_delta is not None:
                    on_delta(delta)

            data = self.create_chat_completion_stream(
                messages,
                temperature,
                budget,
                top_p,
                response_format=response_format,
                on_delta=capture,
                on_reasoning=on_reasoning,
            )
            last_data = data
            content = "".join(fragments)
            if content:
                return LLMResult(content=content, raw=data)
            continue
        reason = extract_finish_reason(last_data or {})
        if reason == "length":
            raise LLMError(f"API 流式输出为空且触发长度截断，已自动提高 max_tokens 至 {last_budget} 后仍未返回正文")
        raise LLMError("API 流式返回中没有 message.content")

    def create_chat_completion(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        temperature = self.config.default_temperature if temperature is None else temperature
        max_tokens = self.config.default_max_tokens if max_tokens is None else max_tokens
        top_p = self.config.default_top_p if top_p is None else top_p
        payload = self._build_payload(
            messages,
            temperature,
            max_tokens,
            top_p,
            stream=False,
            tools=tools,
            tool_choice=tool_choice,
            response_format=response_format,
        )
        last_error: Exception | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                return self._post(payload)
            except Exception as exc:
                last_error = exc
                if attempt >= self.config.max_retries:
                    break
                time.sleep(min(self.config.retry_backoff_base_seconds * (attempt + 1), self.config.retry_backoff_max_seconds))
        message = str(last_error) if last_error else "unknown error"
        raise LLMError(redact_secret(message, self.config.api_key))

    def create_chat_completion_stream(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        top_p: float | None = None,
        response_format: dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
        on_reasoning: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        temperature = self.config.default_temperature if temperature is None else temperature
        max_tokens = self.config.default_max_tokens if max_tokens is None else max_tokens
        top_p = self.config.default_top_p if top_p is None else top_p
        payload = self._build_payload(
            messages,
            temperature,
            max_tokens,
            top_p,
            stream=True,
            response_format=response_format,
        )
        last_error: Exception | None = None
        emitted = False
        for attempt in range(self.config.max_retries + 1):
            try:
                def capture(delta: str) -> None:
                    nonlocal emitted
                    emitted = True
                    if on_delta is not None:
                        on_delta(delta)

                def reasoning() -> None:
                    nonlocal emitted
                    emitted = True
                    if on_reasoning is not None:
                        on_reasoning()

                return self._post_stream(payload, capture, reasoning)
            except Exception as exc:
                last_error = exc
                if emitted or attempt >= self.config.max_retries:
                    break
                time.sleep(min(self.config.retry_backoff_base_seconds * (attempt + 1), self.config.retry_backoff_max_seconds))
        message = str(last_error) if last_error else "unknown error"
        raise LLMError(redact_secret(message, self.config.api_key))

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        top_p: float,
        stream: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if self.config.use_max_completion_tokens:
            payload["max_completion_tokens"] = max_tokens
        if self.config.reasoning_effort:
            payload["reasoning_effort"] = self.config.reasoning_effort
            payload["reasoning"] = {"effort": self.config.reasoning_effort}
        if self.config.thinking != "omit":
            payload["thinking"] = {"type": self.config.thinking}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if response_format:
            payload["response_format"] = response_format
        return payload

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.config.api_url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"网络请求失败: {exc.reason}") from exc

        try:
            data = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise LLMError("API 返回不是合法 JSON") from exc
        if not isinstance(data, dict):
            raise LLMError("API 返回 JSON 顶层不是对象")
        return data

    def _post_stream(
        self,
        payload: dict[str, Any],
        on_delta: Callable[[str], None],
        on_reasoning: Callable[[], None],
    ) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.config.api_url,
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                return self._consume_stream(resp, on_delta, on_reasoning)
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise LLMError(f"HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"网络请求失败: {exc.reason}") from exc

    def _consume_stream(
        self,
        resp: Any,
        on_delta: Callable[[str], None],
        on_reasoning: Callable[[], None],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {"stream": True, "chunks": 0, "reasoning_chunks": 0, "finish_reason": ""}
        for payload in iter_sse_payloads(resp):
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise LLMError("API 流式返回不是合法 JSON") from exc
            if not isinstance(data, dict):
                raise LLMError("API 流式返回 JSON 顶层不是对象")
            delta, reasoning_delta = extract_stream_delta(data)
            if reasoning_delta:
                summary["reasoning_chunks"] += 1
                on_reasoning()
            if delta:
                summary["chunks"] += 1
                on_delta(delta)
            reason = extract_finish_reason(data)
            if reason:
                summary["finish_reason"] = reason
        return summary

    def allow_reasoning_content_fallback(self) -> bool:
        if self.config.reasoning_content_fallback == "true":
            return True
        if self.config.reasoning_content_fallback == "false":
            return False
        value = f"{self.config.api_url} {self.config.model}".lower()
        return "xiaomimimo" in value or "mimo" in self.config.model.lower()


def iter_sse_payloads(resp: Any) -> Iterator[str]:
    event_parts: list[str] = []
    for raw_line in resp:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            if event_parts:
                yield "\n".join(event_parts).strip()
                event_parts = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            event_parts.append(line[5:].lstrip())
            continue
        if event_parts:
            event_parts.append(line.strip())
        else:
            yield line.strip()
    if event_parts:
        yield "\n".join(event_parts).strip()


def extract_content(data: dict[str, Any], allow_reasoning_content: bool = False) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = content_value_to_text(message.get("content"))
                if content:
                    return content
                reasoning_content = reasoning_value_to_text(message)
                if allow_reasoning_content and reasoning_content:
                    return reasoning_content
            if isinstance(first.get("text"), str):
                return first["text"]
    if isinstance(data.get("content"), str):
        return data["content"]
    return ""


def extract_stream_delta(data: dict[str, Any]) -> tuple[str, str]:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            delta = first.get("delta")
            if isinstance(delta, dict):
                content = content_value_to_text(delta.get("content"))
                reasoning_content = reasoning_value_to_text(delta)
                if content or reasoning_content:
                    return content, reasoning_content
            text = content_value_to_text(first.get("text"))
            if text:
                return text, ""
            message = first.get("message")
            if isinstance(message, dict):
                content = content_value_to_text(message.get("content"))
                reasoning_content = reasoning_value_to_text(message)
                if content or reasoning_content:
                    return content, reasoning_content
    return content_value_to_text(data.get("content")), reasoning_value_to_text(data)


def extract_delta_content(data: dict[str, Any], allow_reasoning_content: bool = False) -> str:
    content, reasoning_content = extract_stream_delta(data)
    if content:
        return content
    if allow_reasoning_content and reasoning_content:
        return reasoning_content
    return ""


def content_value_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        text = value.get("text") or value.get("content")
        return text if isinstance(text, str) else ""
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def reasoning_value_to_text(value: dict[str, Any]) -> str:
    for key in ("reasoning_content", "reasoning", "thinking", "thought", "analysis"):
        text = content_value_to_text(value.get(key))
        if text:
            return text
    return ""


def extract_finish_reason(data: dict[str, Any]) -> str:
    top_level_reason = data.get("finish_reason")
    if isinstance(top_level_reason, str):
        return top_level_reason
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        return reason if isinstance(reason, str) else ""
    return ""


def completion_retry_budgets(
    max_tokens: int,
    floors: tuple[int, ...] = (1024, 2048),
    max_retry_tokens: int = 16000,
) -> list[int]:
    first = max(1, int(max_tokens))
    budgets = [first]
    for floor in floors:
        if budgets[-1] >= max_retry_tokens:
            break
        next_budget = min(max(budgets[-1] * 2, floor), max_retry_tokens)
        if next_budget not in budgets:
            budgets.append(next_budget)
    return budgets
