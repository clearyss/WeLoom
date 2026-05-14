from __future__ import annotations

from typing import Any

from .config import load_app_config
from .parallel_llm import ParallelCompletionOptions
from .utils import utc_now_iso


APP_DEFAULTS = load_app_config()


def parallel_options(options: Any) -> ParallelCompletionOptions:
    return ParallelCompletionOptions(
        workers=worker_count(options),
        mode=parallel_mode(options),
        rpm_limit=int(getattr(options, "rpm_limit", APP_DEFAULTS.report_rpm_limit)),
        rate_window=float(getattr(options, "rate_window", APP_DEFAULTS.report_rate_window)),
        request_jitter=float(getattr(options, "request_jitter", APP_DEFAULTS.report_request_jitter)),
        force=bool(options.force),
        refresh_cache=bool(getattr(options, "refresh_cache", APP_DEFAULTS.report_refresh_cache)),
        disable_rate_limit=bool(getattr(options, "disable_rate_limit", APP_DEFAULTS.report_disable_rate_limit)),
    )


def worker_count(options: Any) -> int:
    processes = getattr(options, "processes", None)
    if processes is not None:
        return max(1, int(processes))
    return max(1, int(getattr(options, "concurrency", APP_DEFAULTS.report_concurrency)))


def parallel_mode(options: Any) -> str:
    if getattr(options, "processes", None) is not None:
        return "process"
    value = str(getattr(options, "parallel_mode", APP_DEFAULTS.report_parallel_mode))
    return value if value in {"thread", "process"} else "thread"


def parallel_summary(options: Any) -> dict[str, Any]:
    return {
        "mode": parallel_mode(options),
        "workers": worker_count(options),
        "rpm_limit": 0 if getattr(options, "disable_rate_limit", APP_DEFAULTS.report_disable_rate_limit) else getattr(options, "rpm_limit", APP_DEFAULTS.report_rpm_limit),
        "rate_window": getattr(options, "rate_window", APP_DEFAULTS.report_rate_window),
        "request_jitter": getattr(options, "request_jitter", APP_DEFAULTS.report_request_jitter),
        "refresh_cache": getattr(options, "refresh_cache", APP_DEFAULTS.report_refresh_cache),
    }


def error_meta(message: str) -> dict[str, str]:
    return {"status": "error", "message": message, "generated_at": utc_now_iso()}
