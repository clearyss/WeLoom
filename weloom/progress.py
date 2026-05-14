from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from typing import TextIO

from .config import env_int


PROGRESS_WIDTH = env_int("WELOOM_PROGRESS_WIDTH", 24, minimum=1)


@dataclass
class VisualProgress:
    enabled: bool = True
    stream: TextIO = field(default_factory=lambda: sys.stderr)
    width: int = PROGRESS_WIDTH
    started_at: float = field(default_factory=time.time)

    def stage(self, title: str, detail: str = "") -> None:
        if not self.enabled:
            return
        suffix = f"：{detail}" if detail else ""
        print(f"\n▶ {title}{suffix}", file=self.stream, flush=True)

    def info(self, message: str) -> None:
        if self.enabled:
            print(f"  {message}", file=self.stream, flush=True)

    def warn(self, message: str) -> None:
        if self.enabled:
            print(f"  ⚠ {message}", file=self.stream, flush=True)

    def advance(self, label: str, done: int, total: int, status: str = "") -> None:
        if not self.enabled:
            return
        total = max(total, 1)
        done = min(done, total)
        ratio = done / total
        filled = int(self.width * ratio)
        bar = "█" * filled + "░" * (self.width - filled)
        percent = f"{ratio * 100:5.1f}%"
        elapsed = int(time.time() - self.started_at)
        tail = f" | {status}" if status else ""
        print(
            f"  [{bar}] {done}/{total} {percent} | 用时 {elapsed}s | {label}{tail}",
            file=self.stream,
            flush=True,
        )

    def done(self, message: str) -> None:
        if self.enabled:
            elapsed = int(time.time() - self.started_at)
            print(f"✓ {message}（总用时 {elapsed}s）", file=self.stream, flush=True)
