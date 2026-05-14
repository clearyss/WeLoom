from __future__ import annotations

import concurrent.futures
import json
import multiprocessing
import os
import random
import time
import urllib.error
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from .config import AIConfig, env_float, load_app_config
from .llm import ChatCompletionClient, LLMError
from .utils import normalize_text, redact_secret, sha256_text, utc_now_iso, write_json


REJECTION_MARKERS = ("the request was rejected", "content filter", "considered high risk")
APP_DEFAULTS = load_app_config()
REPORT_TOP_P = env_float("WELOOM_REPORT_TOP_P", 0.9, minimum=0.0, maximum=1.0)


@dataclass(frozen=True)
class CompletionTask:
    task_id: str
    prompt: str
    output_path: Path
    error_path: Path
    cache_dir: Path
    max_tokens: int
    temperature: float
    top_p: float = REPORT_TOP_P


@dataclass(frozen=True)
class ParallelCompletionOptions:
    workers: int = APP_DEFAULTS.report_concurrency
    mode: str = APP_DEFAULTS.report_parallel_mode
    rpm_limit: int = APP_DEFAULTS.report_rpm_limit
    rate_window: float = APP_DEFAULTS.report_rate_window
    request_jitter: float = APP_DEFAULTS.report_request_jitter
    force: bool = APP_DEFAULTS.report_force
    refresh_cache: bool = APP_DEFAULTS.report_refresh_cache
    disable_rate_limit: bool = APP_DEFAULTS.report_disable_rate_limit


@dataclass
class CompletionResult:
    task_id: str
    status: str
    content: str = ""
    output_path: str = ""
    error_path: str = ""
    elapsed: float = 0.0
    rate_wait: float = 0.0
    cache_key: str = ""
    usage: dict[str, Any] | None = None
    error: str = ""


class ThreadRateLimiter:
    def __init__(self, rpm_limit: int, window_seconds: float):
        self.rpm_limit = rpm_limit
        self.window_seconds = window_seconds
        self.lock = Lock()
        self.timestamps: list[float] = []

    def acquire(self) -> float:
        if self.rpm_limit <= 0 or self.window_seconds <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self.lock:
                now = time.time()
                cutoff = now - self.window_seconds
                self.timestamps = [item for item in self.timestamps if item > cutoff]
                if len(self.timestamps) < self.rpm_limit:
                    self.timestamps.append(now)
                    return round(waited, 3)
                sleep_seconds = max(0.05, self.window_seconds - (now - self.timestamps[0]) + 0.05)
            time.sleep(sleep_seconds)
            waited += sleep_seconds


def run_parallel_completions(
    tasks: list[CompletionTask],
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
    on_result: Callable[[CompletionResult], None] | None = None,
) -> list[CompletionResult]:
    if not tasks:
        return []
    workers = max(1, int(options.workers))
    mode = options.mode if options.mode in {"thread", "process"} else "thread"
    if workers == 1:
        limiter = make_thread_limiter(options)
        results = []
        for task in tasks:
            result = run_completion_task(task, config, system_prompt, options, limiter)
            results.append(result)
            if on_result:
                on_result(result)
        return results
    if mode == "process":
        return run_process_pool(tasks, config, system_prompt, options, on_result)
    return run_thread_pool(tasks, config, system_prompt, options, on_result)


def run_thread_pool(
    tasks: list[CompletionTask],
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
    on_result: Callable[[CompletionResult], None] | None,
) -> list[CompletionResult]:
    limiter = make_thread_limiter(options)
    results: list[CompletionResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, options.workers)) as executor:
        future_map = {
            executor.submit(run_completion_task, task, config, system_prompt, options, limiter): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            results.append(result)
            if on_result:
                on_result(result)
    return results


def run_process_pool(
    tasks: list[CompletionTask],
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
    on_result: Callable[[CompletionResult], None] | None,
) -> list[CompletionResult]:
    manager, limiter = make_process_limiter(options)
    results: list[CompletionResult] = []
    try:
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, options.workers), mp_context=context) as executor:
            future_map = {
                executor.submit(run_completion_task_worker, task, asdict(config), system_prompt, asdict(options), limiter): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(future_map):
                result = future.result()
                results.append(result)
                if on_result:
                    on_result(result)
    finally:
        if manager is not None:
            manager.shutdown()
    return results


def run_completion_task_worker(
    task: CompletionTask,
    config_data: dict[str, Any],
    system_prompt: str,
    options_data: dict[str, Any],
    limiter: dict[str, Any] | None,
) -> CompletionResult:
    return run_completion_task(
        task,
        AIConfig(**config_data),
        system_prompt,
        ParallelCompletionOptions(**options_data),
        limiter,
    )


def run_completion_task(
    task: CompletionTask,
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
    limiter: Any,
) -> CompletionResult:
    task.output_path.parent.mkdir(parents=True, exist_ok=True)
    task.error_path.parent.mkdir(parents=True, exist_ok=True)
    if task.output_path.exists() and not options.force:
        return CompletionResult(
            task_id=task.task_id,
            status="skipped",
            content=task.output_path.read_text(encoding="utf-8", errors="replace"),
            output_path=str(task.output_path.resolve()),
        )
    cache_key = request_cache_key(config, system_prompt, task.prompt, task.max_tokens, task.temperature, task.top_p)
    cache_path = task.cache_dir / f"{cache_key}.json"
    if cache_path.exists() and not options.force and not options.refresh_cache:
        cached = load_cache(cache_path)
        content = normalize_text(cached.get("content", "")) if cached else ""
        if content:
            write_text_atomic(task.output_path, content)
            unlink_if_exists(task.error_path)
            return CompletionResult(
                task_id=task.task_id,
                status="cached",
                content=content,
                output_path=str(task.output_path.resolve()),
                cache_key=cache_key,
                usage=cached.get("usage", {}) if cached else {},
            )
    try:
        if options.request_jitter > 0:
            time.sleep(random.uniform(0, options.request_jitter))
        rate_wait = acquire_rate_slot(limiter)
        started = time.time()
        result = ChatCompletionClient(config).complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": task.prompt},
            ],
            temperature=task.temperature,
            max_tokens=task.max_tokens,
            top_p=task.top_p,
        )
        elapsed = round(time.time() - started, 2)
        content = normalize_text(result.content)
        if not content:
            raise LLMError("API 返回空报告")
        if any(marker in content.lower() for marker in REJECTION_MARKERS):
            raise LLMError(f"API 返回拒绝内容：{content[:200]}")
        write_text_atomic(task.output_path, content)
        write_cache(cache_path, cache_key, config, task, system_prompt, result.raw, content)
        unlink_if_exists(task.error_path)
        return CompletionResult(
            task_id=task.task_id,
            status="ok",
            content=content,
            output_path=str(task.output_path.resolve()),
            elapsed=elapsed,
            rate_wait=rate_wait,
            cache_key=cache_key,
            usage=result.raw.get("usage", {}) if isinstance(result.raw, dict) else {},
        )
    except Exception as exc:
        error_message = format_error(exc, config.api_key)
        write_json(
            task.error_path,
            {
                "status": "error",
                "task_id": task.task_id,
                "type": type(exc).__name__,
                "message": error_message,
                "generated_at": utc_now_iso(),
            },
        )
        return CompletionResult(
            task_id=task.task_id,
            status="error",
            output_path=str(task.output_path.resolve()),
            error_path=str(task.error_path.resolve()),
            cache_key=cache_key,
            error=error_message,
        )


def make_thread_limiter(options: ParallelCompletionOptions) -> ThreadRateLimiter | None:
    if options.disable_rate_limit or options.rpm_limit <= 0:
        return None
    return ThreadRateLimiter(options.rpm_limit, options.rate_window)


def make_process_limiter(options: ParallelCompletionOptions) -> tuple[multiprocessing.managers.SyncManager | None, dict[str, Any] | None]:
    if options.disable_rate_limit or options.rpm_limit <= 0:
        return None, None
    manager = multiprocessing.Manager()
    return manager, {
        "lock": manager.Lock(),
        "timestamps": manager.list(),
        "rpm_limit": int(options.rpm_limit),
        "window_seconds": float(options.rate_window),
    }


def acquire_rate_slot(limiter: Any) -> float:
    if limiter is None:
        return 0.0
    if hasattr(limiter, "acquire"):
        return float(limiter.acquire())
    waited = 0.0
    while True:
        with limiter["lock"]:
            now = time.time()
            cutoff = now - float(limiter["window_seconds"])
            timestamps = limiter["timestamps"]
            while len(timestamps) > 0 and float(timestamps[0]) <= cutoff:
                timestamps.pop(0)
            if len(timestamps) < int(limiter["rpm_limit"]):
                timestamps.append(now)
                return round(waited, 3)
            oldest = float(timestamps[0])
            sleep_seconds = max(0.05, float(limiter["window_seconds"]) - (now - oldest) + 0.05)
        time.sleep(sleep_seconds)
        waited += sleep_seconds


def request_cache_key(
    config: AIConfig,
    system_prompt: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    payload = {
        "api_url": config.api_url,
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "thinking": getattr(config, "thinking", "omit"),
        "use_max_completion_tokens": config.use_max_completion_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "prompt": prompt,
    }
    return sha256_text(json.dumps(payload, ensure_ascii=False, sort_keys=True))


def load_cache(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def write_cache(
    path: Path,
    cache_key: str,
    config: AIConfig,
    task: CompletionTask,
    system_prompt: str,
    raw: dict[str, Any],
    content: str,
) -> None:
    payload = {
        "version": 2,
        "created_at": utc_now_iso(),
        "cache_key": cache_key,
        "model": config.model,
        "system_sha256": sha256_text(system_prompt),
        "prompt_sha256": sha256_text(task.prompt),
        "max_tokens": task.max_tokens,
        "temperature": task.temperature,
        "top_p": task.top_p,
        "content": content,
        "usage": raw.get("usage", {}) if isinstance(raw, dict) else {},
        "raw": raw,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    temp.replace(path)


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.parent / f".{path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    temp.write_text(text.strip() + "\n", encoding="utf-8", newline="\n")
    temp.replace(path)


def unlink_if_exists(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass


def format_error(exc: Exception, secret: str) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:800]
            return redact_secret(f"HTTP {exc.code}: {detail}", secret)
        except Exception:
            return redact_secret(str(exc), secret)
    return redact_secret(str(exc), secret)
