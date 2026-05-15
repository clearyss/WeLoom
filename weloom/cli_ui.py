from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, TextIO

from .response_style import sanitize_final_reply


STREAM_GUARD_CHARS = 48
STREAM_GUARD_MARKS = ("。", "！", "？", "\n", "…")
THINKING_TEXT = "思考中..."


def supports_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return hasattr(stream, "isatty") and stream.isatty()


def paint(text: str, code: str, enabled: bool) -> str:
    return f"\033[{code}m{text}\033[0m" if enabled else text


@dataclass
class StreamingReplyRenderer:
    stream: TextIO = sys.stdout
    buffer: str = ""
    released: bool = False

    def feed(self, delta: str) -> None:
        if not delta:
            return
        if self.released:
            self._write(delta)
            return
        self.buffer += delta
        if len(self.buffer) >= STREAM_GUARD_CHARS or any(mark in self.buffer for mark in STREAM_GUARD_MARKS):
            value = sanitize_final_reply(self.buffer)
            self.buffer = ""
            self.released = True
            if value:
                self._write(value)

    def close(self, final_text: str) -> None:
        if not self.released:
            self.buffer = ""
            self.released = True
            if final_text:
                self._write(final_text)

    def _write(self, text: str) -> None:
        print(text, end="", file=self.stream, flush=True)


@dataclass
class ChatConsole:
    assistant_name: str
    stream_enabled: bool = False
    plain: bool = False
    out: TextIO = sys.stdout
    err: TextIO = sys.stderr
    color: bool = field(init=False)

    def __post_init__(self) -> None:
        self.color = False if self.plain else supports_color(self.out)

    def banner(self) -> None:
        if self.plain:
            return
        title = paint("🌌 WeLoom Chat", "1;36", self.color)
        stream_state = "流式" if self.stream_enabled else "非流式"
        trace_hint = paint("/trace", "36", self.color)
        stream_hint = paint("/stream", "36", self.color)
        exit_hint = paint("/exit", "36", self.color)
        print(f"\n{title}")
        print(paint("─" * 44, "90", self.color))
        print(f"当前：{stream_state}输出｜命令：{trace_hint}  {stream_hint}  {exit_hint}")
        print(paint("─" * 44, "90", self.color))

    def help(self) -> None:
        lines = [
            ("/exit 或 /quit", "退出聊天"),
            ("/trace", "开关公开检索轨迹"),
            ("/stream", "开关流式输出"),
            ("/stream on|off", "显式开启或关闭流式输出"),
            ("/help", "查看命令"),
        ]
        print(paint("可用命令", "1;36", self.color), file=self.out)
        for name, desc in lines:
            print(f"  {paint(name, '36', self.color):<18} {desc}", file=self.out)

    def prompt(self) -> str:
        return f"{paint('你', '1;32', self.color)}> "

    def status(self, message: str) -> None:
        if self.plain:
            return
        print(paint(f"  · {message}...", "90", self.color), file=self.err, flush=True)

    def system(self, message: str) -> None:
        print(paint(f"◇ {message}", "33", self.color), file=self.out)

    def warning(self, message: str) -> None:
        print(paint(f"⚠ {message}", "33", self.color), file=self.err)

    def reasoning(self) -> None:
        if self.plain:
            return
        print(paint(THINKING_TEXT, "90", self.color), file=self.err, flush=True)

    def trace(self, payload: dict[str, Any]) -> None:
        print(
            paint("公开检索轨迹", "1;35", self.color),
            file=self.err,
        )
        print(json.dumps(payload, ensure_ascii=False, indent=2), file=self.err)

    def assistant_start(self) -> StreamingReplyRenderer:
        print(f"{paint(self.assistant_name, '1;35', self.color)}> ", end="", file=self.out, flush=True)
        return StreamingReplyRenderer(self.out)

    def assistant_message(self, content: str) -> None:
        print(f"{paint(self.assistant_name, '1;35', self.color)}> {content}", file=self.out)

    def finish_line(self) -> None:
        print(file=self.out, flush=True)
