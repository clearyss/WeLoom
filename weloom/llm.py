from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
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
        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": False,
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

    def allow_reasoning_content_fallback(self) -> bool:
        if self.config.reasoning_content_fallback == "true":
            return True
        if self.config.reasoning_content_fallback == "false":
            return False
        value = f"{self.config.api_url} {self.config.model}".lower()
        return "xiaomimimo" in value or "mimo" in self.config.model.lower()


def extract_content(data: dict[str, Any], allow_reasoning_content: bool = False) -> str:
    choices = data.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str) and content:
                    return content
                reasoning_content = message.get("reasoning_content")
                if allow_reasoning_content and isinstance(reasoning_content, str):
                    return reasoning_content
            if isinstance(first.get("text"), str):
                return first["text"]
    if isinstance(data.get("content"), str):
        return data["content"]
    return ""


def extract_finish_reason(data: dict[str, Any]) -> str:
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
