from __future__ import annotations

from .config import AIConfig, env_float, env_int
from .llm import ChatCompletionClient
from .parallel_llm import CompletionTask, ParallelCompletionOptions, load_cache, request_cache_key
from .utils import normalize_text


DYNAMIC_SECTION_MARKER = "\n---\n\n# 当前联系人/会话摘要"
PROMPT_CACHE_MIN_PENDING_TASKS = env_int("WELOOM_PROMPT_CACHE_MIN_PENDING_TASKS", 3, minimum=1)
PROMPT_CACHE_MIN_PREFIX_CHARS = env_int("WELOOM_PROMPT_CACHE_MIN_PREFIX_CHARS", 1200, minimum=1)
PROMPT_CACHE_WARM_MAX_TOKENS = env_int("WELOOM_PROMPT_CACHE_WARM_MAX_TOKENS", 1, minimum=1)
PROMPT_CACHE_WARM_TEMPERATURE = env_float("WELOOM_PROMPT_CACHE_WARM_TEMPERATURE", 0.0, minimum=0.0)
PROMPT_CACHE_WARM_TOP_P = env_float("WELOOM_PROMPT_CACHE_WARM_TOP_P", 0.1, minimum=0.0, maximum=1.0)


def extract_stable_prompt_prefix(prompt: str) -> str:
    index = prompt.find(DYNAMIC_SECTION_MARKER)
    if index < 0:
        return ""
    return prompt[:index].rstrip()


def count_pending_api_tasks(
    tasks: list[CompletionTask],
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
) -> int:
    if options.force or options.refresh_cache:
        return len(tasks)
    pending = 0
    for task in tasks:
        cache_key = request_cache_key(config, system_prompt, task.prompt, task.max_tokens, task.temperature, task.top_p)
        cached = load_cache(task.cache_dir / f"{cache_key}.json")
        content = normalize_text(cached.get("content", "")) if cached else ""
        if not content:
            pending += 1
    return pending


def warm_prompt_cache(
    config: AIConfig,
    system_prompt: str,
    prompt_prefix: str,
) -> None:
    ChatCompletionClient(config).create_chat_completion(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt_prefix},
        ],
        temperature=PROMPT_CACHE_WARM_TEMPERATURE,
        max_tokens=PROMPT_CACHE_WARM_MAX_TOKENS,
        top_p=PROMPT_CACHE_WARM_TOP_P,
    )


def warm_chunk_prompt_cache_if_useful(
    tasks: list[CompletionTask],
    config: AIConfig,
    system_prompt: str,
    options: ParallelCompletionOptions,
    min_pending_tasks: int = PROMPT_CACHE_MIN_PENDING_TASKS,
    min_prefix_chars: int = PROMPT_CACHE_MIN_PREFIX_CHARS,
) -> str:
    if len(tasks) < min_pending_tasks:
        return ""
    pending = count_pending_api_tasks(tasks, config, system_prompt, options)
    if pending < min_pending_tasks:
        return ""
    prefix = extract_stable_prompt_prefix(tasks[0].prompt)
    if len(prefix) < min_prefix_chars:
        return ""
    warm_prompt_cache(config, system_prompt, prefix)
    return f"已预热模型上下文缓存前缀：{len(prefix)} 字符，待请求 {pending} 个。"
