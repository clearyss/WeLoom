from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


DEFAULT_ENV_FILE = ".env"
DEFAULT_API_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-v4-pro"
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_THINKING = "enabled"


class ConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class AIConfig:
    api_url: str
    api_key: str
    model: str
    timeout_seconds: int = 60
    max_retries: int = 2
    reasoning_effort: str = DEFAULT_REASONING_EFFORT
    use_max_completion_tokens: bool = True
    thinking: str = DEFAULT_THINKING
    enable_tool_calls: bool = True
    max_tool_rounds: int = 4
    default_temperature: float = 0.7
    default_top_p: float = 0.95
    default_max_tokens: int = 900
    retry_token_floors: tuple[int, ...] = (1024, 2048)
    retry_max_tokens: int = 16000
    retry_backoff_base_seconds: float = 2.0
    retry_backoff_max_seconds: float = 5.0
    reasoning_content_fallback: str = "auto"
    tool_planner_temperature: float = 0.15
    tool_planner_top_p: float = 0.9
    tool_planner_max_tokens: int = 1800
    tool_max_calls_per_round: int = 4
    tool_output_max_chars: int = 3500
    tool_result_items: int = 5

    @property
    def has_key(self) -> bool:
        value = self.api_key.strip()
        return bool(value and value not in {"replace-with-your-api-key", "your-api-key", "sk-..."})


@dataclass(frozen=True)
class AppConfig:
    env_file: str = DEFAULT_ENV_FILE
    db_path: str = "storage/weloom.sqlite"
    owner_name: str = "星渊清梦"
    data_dir: str = "data"
    profile_path: str = "storage/profile.json"
    reports_dir: str = "storage/reports"
    reply_dataset_path: str = "storage/reply_dataset.jsonl"
    prompt_dir: str = "storage/prompts"
    report_target_chars: int = 60000
    report_group_size: int = 3
    report_nontext_cap: int = 180
    report_max_tokens: int = 12000
    report_chunk_max_tokens: int = 8000
    report_temperature: float = 0.2
    report_force: bool = False
    report_dry_run: bool = False
    report_allow_fallback: bool = True
    report_skip_import: bool = False
    report_skip_index: bool = False
    report_concurrency: int = 4
    report_processes: int | None = None
    report_parallel_mode: str = "thread"
    report_rpm_limit: int = 80
    report_rate_window: float = 60.0
    report_disable_rate_limit: bool = False
    report_request_jitter: float = 0.3
    report_refresh_cache: bool = False
    export_limit: int = 0
    export_min_quality: float = 0.45
    query_limit: int = 8
    chat_show_trace: bool = False
    chat_disable_tool_calls: bool = False
    chat_max_tool_rounds: int | None = None
    chat_stream: bool = False


def load_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                values[key] = value
    return values


@lru_cache(maxsize=16)
def cached_dotenv(path_text: str) -> dict[str, str]:
    return load_dotenv(Path(path_text))


def default_env_file() -> Path:
    value = os.environ.get("WELOOM_ENV_FILE", "").strip()
    return Path(value) if value else Path.cwd() / DEFAULT_ENV_FILE


def env_get(name: str, default: str = "", env_file: Path | None = None, dotenv: dict[str, str] | None = None) -> str:
    values = dotenv if dotenv is not None else cached_dotenv(str(env_file or default_env_file()))
    lower = name.lower()
    return (
        os.environ.get(name)
        or os.environ.get(lower)
        or values.get(name)
        or values.get(lower)
        or default
    )


def env_str(name: str, default: str = "", env_file: Path | None = None) -> str:
    return env_get(name, default, env_file)


def env_int(name: str, default: int, env_file: Path | None = None, minimum: int | None = None, maximum: int | None = None) -> int:
    value = env_get(name, str(default), env_file)
    try:
        parsed = int(value)
    except ValueError:
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def env_optional_int(name: str, default: int | None = None, env_file: Path | None = None) -> int | None:
    value = env_get(name, "" if default is None else str(default), env_file).strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def env_float(name: str, default: float, env_file: Path | None = None, minimum: float | None = None, maximum: float | None = None) -> float:
    value = env_get(name, str(default), env_file)
    try:
        parsed = float(value)
    except ValueError:
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    if maximum is not None:
        parsed = min(maximum, parsed)
    return parsed


def env_bool(name: str, default: bool, env_file: Path | None = None) -> bool:
    value = env_get(name, "true" if default else "false", env_file).strip().lower()
    if value in {"1", "true", "yes", "y", "on", "是"}:
        return True
    if value in {"0", "false", "no", "n", "off", "否"}:
        return False
    return default


def env_int_tuple(name: str, default: tuple[int, ...], env_file: Path | None = None) -> tuple[int, ...]:
    value = env_get(name, ",".join(str(item) for item in default), env_file)
    parsed: list[int] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            parsed.append(int(item))
        except ValueError:
            continue
    return tuple(parsed) if parsed else default


def env_choice(name: str, default: str, choices: set[str], env_file: Path | None = None) -> str:
    value = env_get(name, default, env_file).strip()
    return value if value in choices else default


def load_app_config(env_file: Path | None = None) -> AppConfig:
    dotenv = cached_dotenv(str(env_file or default_env_file()))

    def get(name: str, default: str = "") -> str:
        return env_get(name, default, env_file, dotenv)

    def get_int(name: str, default: int) -> int:
        return env_int(name, default, env_file)

    def get_float(name: str, default: float) -> float:
        return env_float(name, default, env_file)

    def get_bool(name: str, default: bool) -> bool:
        return env_bool(name, default, env_file)

    return AppConfig(
        env_file=get("WELOOM_ENV_FILE", DEFAULT_ENV_FILE),
        db_path=get("WELOOM_DB_PATH", "storage/weloom.sqlite"),
        owner_name=get("WELOOM_OWNER_NAME", "星渊清梦"),
        data_dir=get("WELOOM_DATA_DIR", "data"),
        profile_path=get("WELOOM_PROFILE_PATH", "storage/profile.json"),
        reports_dir=get("WELOOM_REPORTS_DIR", "storage/reports"),
        reply_dataset_path=get("WELOOM_REPLY_DATASET_PATH", "storage/reply_dataset.jsonl"),
        prompt_dir=get("WELOOM_PROMPT_DIR", "storage/prompts"),
        report_target_chars=get_int("WELOOM_REPORT_TARGET_CHARS", 60000),
        report_group_size=get_int("WELOOM_REPORT_GROUP_SIZE", 3),
        report_nontext_cap=get_int("WELOOM_REPORT_NONTEXT_CAP", 180),
        report_max_tokens=get_int("WELOOM_REPORT_MAX_TOKENS", 12000),
        report_chunk_max_tokens=get_int("WELOOM_REPORT_CHUNK_MAX_TOKENS", 8000),
        report_temperature=get_float("WELOOM_REPORT_TEMPERATURE", 0.2),
        report_force=get_bool("WELOOM_REPORT_FORCE", False),
        report_dry_run=get_bool("WELOOM_REPORT_DRY_RUN", False),
        report_allow_fallback=get_bool("WELOOM_REPORT_ALLOW_FALLBACK", True),
        report_skip_import=get_bool("WELOOM_REPORT_SKIP_IMPORT", False),
        report_skip_index=get_bool("WELOOM_REPORT_SKIP_INDEX", False),
        report_concurrency=get_int("WELOOM_REPORT_CONCURRENCY", 4),
        report_processes=env_optional_int("WELOOM_REPORT_PROCESSES", None, env_file),
        report_parallel_mode=env_choice("WELOOM_REPORT_PARALLEL_MODE", "thread", {"thread", "process"}, env_file),
        report_rpm_limit=get_int("WELOOM_REPORT_RPM_LIMIT", 80),
        report_rate_window=get_float("WELOOM_REPORT_RATE_WINDOW", 60.0),
        report_disable_rate_limit=get_bool("WELOOM_REPORT_DISABLE_RATE_LIMIT", False),
        report_request_jitter=get_float("WELOOM_REPORT_REQUEST_JITTER", 0.3),
        report_refresh_cache=get_bool("WELOOM_REPORT_REFRESH_CACHE", False),
        export_limit=get_int("WELOOM_EXPORT_LIMIT", 0),
        export_min_quality=get_float("WELOOM_EXPORT_MIN_QUALITY", 0.45),
        query_limit=get_int("WELOOM_QUERY_LIMIT", 8),
        chat_show_trace=get_bool("WELOOM_CHAT_SHOW_TRACE", False),
        chat_disable_tool_calls=get_bool("WELOOM_CHAT_DISABLE_TOOL_CALLS", False),
        chat_max_tool_rounds=env_optional_int("WELOOM_CHAT_MAX_TOOL_ROUNDS", None, env_file),
        chat_stream=get_bool("WELOOM_CHAT_STREAM", False),
    )


def load_ai_config(env_file: Path | None = None, require_key: bool = True) -> AIConfig:
    env_file = env_file or default_env_file()
    dotenv = cached_dotenv(str(env_file))

    def get(name: str, default: str = "") -> str:
        return env_get(name, default, env_file, dotenv)

    def get_int(name: str, default: int) -> int:
        return env_int(name, default, env_file)

    def get_float(name: str, default: float) -> float:
        return env_float(name, default, env_file)

    def get_bool(name: str, default: bool) -> bool:
        return env_bool(name, default, env_file)

    cfg = AIConfig(
        api_url=get("AI_API_URL", DEFAULT_API_URL),
        api_key=get("AI_API_KEY", ""),
        model=get("AI_MODEL", DEFAULT_MODEL),
        timeout_seconds=get_int("AI_TIMEOUT_SECONDS", 60),
        max_retries=get_int("AI_MAX_RETRIES", 2),
        reasoning_effort=get("AI_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
        use_max_completion_tokens=get_bool("AI_USE_MAX_COMPLETION_TOKENS", True),
        thinking=get("AI_THINKING", DEFAULT_THINKING),
        enable_tool_calls=get_bool("AI_ENABLE_TOOL_CALLS", True),
        max_tool_rounds=get_int("AI_MAX_TOOL_ROUNDS", 4),
        default_temperature=get_float("AI_DEFAULT_TEMPERATURE", 0.7),
        default_top_p=get_float("AI_DEFAULT_TOP_P", 0.95),
        default_max_tokens=get_int("AI_DEFAULT_MAX_TOKENS", 900),
        retry_token_floors=env_int_tuple("AI_RETRY_TOKEN_FLOORS", (1024, 2048), env_file),
        retry_max_tokens=get_int("AI_RETRY_MAX_TOKENS", 16000),
        retry_backoff_base_seconds=get_float("AI_RETRY_BACKOFF_BASE_SECONDS", 2.0),
        retry_backoff_max_seconds=get_float("AI_RETRY_BACKOFF_MAX_SECONDS", 5.0),
        reasoning_content_fallback=get("AI_REASONING_CONTENT_FALLBACK", "auto"),
        tool_planner_temperature=get_float("AI_TOOL_PLANNER_TEMPERATURE", 0.15),
        tool_planner_top_p=get_float("AI_TOOL_PLANNER_TOP_P", 0.9),
        tool_planner_max_tokens=get_int("AI_TOOL_PLANNER_MAX_TOKENS", 1800),
        tool_max_calls_per_round=get_int("AI_TOOL_MAX_CALLS_PER_ROUND", 4),
        tool_output_max_chars=get_int("AI_TOOL_OUTPUT_MAX_CHARS", 3500),
        tool_result_items=get_int("AI_TOOL_RESULT_ITEMS", 5),
    )
    if require_key and not cfg.has_key:
        raise ConfigError("未找到 AI_API_KEY。请在环境变量或本地 .env 中配置，源码不会保存密钥。")
    if cfg.thinking and cfg.thinking not in {"enabled", "disabled", "omit"}:
        raise ConfigError("AI_THINKING 只能是 enabled、disabled 或 omit。")
    if cfg.reasoning_content_fallback not in {"auto", "true", "false"}:
        raise ConfigError("AI_REASONING_CONTENT_FALLBACK 只能是 auto、true 或 false。")
    if cfg.max_tool_rounds < 0 or cfg.max_tool_rounds > 8:
        raise ConfigError("AI_MAX_TOOL_ROUNDS 必须在 0 到 8 之间。")
    if cfg.default_max_tokens <= 0 or cfg.retry_max_tokens <= 0:
        raise ConfigError("AI_DEFAULT_MAX_TOKENS 和 AI_RETRY_MAX_TOKENS 必须大于 0。")
    if cfg.tool_max_calls_per_round < 1 or cfg.tool_result_items < 1:
        raise ConfigError("AI_TOOL_MAX_CALLS_PER_ROUND 和 AI_TOOL_RESULT_ITEMS 必须大于 0。")
    return cfg
