from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AIConfig, env_int
from .parallel_llm import CompletionTask, run_parallel_completions
from .progress import VisualProgress
from .report_budget import context_limited_max_tokens, fit_group_to_context, pack_context_groups, prompt_fits_context
from .report_fallback import build_fallback_persona_profile
from .report_prompts import build_persona_profile_prompt, load_analysis_system_prompt
from .utils import normalize_text, sha256_file, write_json


PERSONA_MATERIAL_CHARS = env_int("WELOOM_PERSONA_MATERIAL_CHARS", 2400, minimum=1)
PERSONA_INTERMEDIATE_CHARS = env_int("WELOOM_PERSONA_INTERMEDIATE_CHARS", 4200, minimum=1)
PERSONA_MAIN_REPORT_CHARS = env_int("WELOOM_PERSONA_MAIN_REPORT_CHARS", 50000, minimum=1)


def build_persona_profile_parallel(
    api_config: AIConfig,
    person_results: list[dict[str, Any]],
    main_report: Path,
    options: Any,
    paths: dict[str, Path],
    progress: VisualProgress,
) -> dict[str, Any]:
    from .report_builder import fallback_meta, write_text
    from .report_parallel_options import parallel_options

    profile_path = options.reports_dir / "persona_profile.md"
    error_path = profile_path.with_suffix(".error.json")
    if profile_path.exists() and not options.force:
        return persona_result(profile_path, "skipped", error_path)
    inputs = build_persona_inputs(person_results)
    if not inputs:
        return {}
    main_text = main_report.read_text(encoding="utf-8", errors="replace") if main_report.exists() else ""
    final_inputs = compress_persona_inputs(api_config, inputs, main_text, options, paths, progress)
    system_prompt = load_analysis_system_prompt()
    final_inputs = fit_group_to_context(
        final_inputs,
        lambda values: build_persona_profile_prompt(
            options.owner_name,
            "persona_profile_final",
            values,
            main_report=normalize_text(main_text, max_chars=PERSONA_MAIN_REPORT_CHARS),
            mode="final",
        ),
        options.max_tokens,
        system_prompt,
    )
    prompt = build_persona_profile_prompt(
        options.owner_name,
        "persona_profile_final",
        final_inputs,
        main_report=normalize_text(main_text, max_chars=PERSONA_MAIN_REPORT_CHARS),
        mode="final",
    )
    task = CompletionTask(
        task_id="persona_profile_final",
        prompt=prompt,
        output_path=profile_path,
        error_path=error_path,
        cache_dir=paths["cache"],
        max_tokens=context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
        temperature=options.temperature,
    )
    progress.stage("生成人物档案控制提示词", f"输入 {len(final_inputs)} 组")
    result = run_parallel_completions([task], api_config, system_prompt, parallel_options(options), None)[0]
    status = result.status
    if result.status == "error":
        if not options.allow_fallback:
            return persona_result(profile_path, "error", error_path, result.error)
        content = build_fallback_persona_profile(
            options.owner_name,
            "persona_profile_final",
            final_inputs,
            RuntimeError(result.error),
            main_text,
        )
        write_text(profile_path, content)
        write_json(profile_path.with_suffix(".fallback.json"), fallback_meta(RuntimeError(result.error)))
        status = "fallback"
    elif profile_path.with_suffix(".fallback.json").exists():
        status = "fallback"
    if error_path.exists() and status != "error":
        error_path.unlink()
    return persona_result(profile_path, status, error_path)


def build_batch_tasks(
    options: Any,
    paths: dict[str, Path],
    batches: list[list[dict[str, str]]],
    batch_dir: Path,
    prefix: str = "persona_batch",
) -> list[CompletionTask]:
    tasks: list[CompletionTask] = []
    system_prompt = load_analysis_system_prompt()
    for index, group in enumerate(batches, start=1):
        out = batch_dir / f"{prefix}_{index:03d}.md"
        title = f"{prefix}_{index:03d}"
        fitted_group = fit_group_to_context(
            group,
            lambda values, item_title=title: build_persona_profile_prompt(options.owner_name, item_title, values, mode="batch"),
            options.max_tokens,
            system_prompt,
        )
        prompt = build_persona_profile_prompt(
            options.owner_name,
            title,
            fitted_group,
            mode="batch",
        )
        tasks.append(
            CompletionTask(
                task_id=title,
                prompt=prompt,
                output_path=out,
                error_path=out.with_suffix(".error.json"),
                cache_dir=paths["cache"],
                max_tokens=context_limited_max_tokens(prompt, options.max_tokens, system_prompt),
                temperature=options.temperature,
            )
        )
    return tasks


def compress_persona_inputs(
    api_config: AIConfig,
    inputs: list[dict[str, str]],
    main_text: str,
    options: Any,
    paths: dict[str, Path],
    progress: VisualProgress,
) -> list[dict[str, str]]:
    from .report_builder import fallback_meta, write_text
    from .report_parallel_options import parallel_options

    current = inputs
    round_index = 1
    system_prompt = load_analysis_system_prompt()
    while len(current) > 1 and not persona_final_fits(current, main_text, options, system_prompt):
        batches = pack_context_groups(
            current,
            lambda group: build_persona_profile_prompt(options.owner_name, "persona_batch_planning", group, mode="batch"),
            options.max_tokens,
            system_prompt,
            min_group_size=2,
        )
        batch_dir = paths["work"] / "persona_profile_batches" / f"round_{round_index:02d}"
        batch_dir.mkdir(parents=True, exist_ok=True)
        prefix = "persona_batch" if round_index == 1 else f"persona_merge_{round_index:02d}"
        tasks = build_batch_tasks(options, paths, batches, batch_dir, prefix)
        progress.stage("生成人物档案分批控制稿", f"第 {round_index} 轮，动态批次 {len(tasks)} 个")
        completions = run_parallel_completions(tasks, api_config, system_prompt, parallel_options(options), None)
        next_inputs: list[dict[str, str]] = []
        for result in sorted(completions, key=lambda item: item.task_id):
            out = Path(result.output_path)
            content = result.content
            group_index = int(result.task_id.rsplit("_", 1)[-1])
            group = batches[group_index - 1]
            if result.status == "error":
                content = build_fallback_persona_profile(options.owner_name, result.task_id, group, RuntimeError(result.error))
                write_text(out, content)
                write_json(out.with_suffix(".fallback.json"), fallback_meta(RuntimeError(result.error)))
            next_inputs.append(
                {
                    "title": result.task_id,
                    "path": str(out.resolve()),
                    "content": normalize_text(content, max_chars=PERSONA_INTERMEDIATE_CHARS),
                }
            )
        current = next_inputs
        round_index += 1
    return current


def persona_final_fits(
    inputs: list[dict[str, str]],
    main_text: str,
    options: Any,
    system_prompt: str,
) -> bool:
    prompt = build_persona_profile_prompt(
        options.owner_name,
        "persona_profile_final_planning",
        inputs,
        main_report=normalize_text(main_text, max_chars=PERSONA_MAIN_REPORT_CHARS),
        mode="final",
    )
    return prompt_fits_context(prompt, options.max_tokens, system_prompt)


def build_persona_inputs(person_results: list[dict[str, Any]]) -> list[dict[str, str]]:
    inputs: list[dict[str, str]] = []
    for item in person_results:
        path = Path(str(item.get("report_path", "")))
        if not path.exists():
            continue
        content = extract_persona_material(path.read_text(encoding="utf-8", errors="replace"))
        title = str(item.get("display_name") or path.stem)
        inputs.append({"title": title, "path": str(path.resolve()), "content": content})
    return inputs


def extract_persona_material(text: str, max_chars: int = PERSONA_MATERIAL_CHARS) -> str:
    text = normalize_text(text)
    if len(text) <= max_chars:
        return text
    wanted = {
        "联系人概要",
        "我方长期记忆",
        "我方表达风格",
        "关系假设排序",
        "后续聊天可用提醒",
    }
    parts: list[str] = []
    current_title = ""
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("## "):
            if current_title in wanted and current_lines:
                parts.append("\n".join(current_lines))
            current_title = line.lstrip("#").strip()
            current_lines = [line]
        else:
            current_lines.append(line)
    if current_title in wanted and current_lines:
        parts.append("\n".join(current_lines))
    material = normalize_text("\n\n".join(parts), max_chars=max_chars)
    return material or normalize_text(text, max_chars=max_chars)


def persona_result(profile_path: Path, status: str, error_path: Path, error: str | None = None) -> dict[str, Any]:
    result = {
        "path": str(profile_path.resolve()),
        "exists": profile_path.exists(),
        "status": status,
        "sha256": sha256_file(profile_path) if profile_path.exists() else "",
        "bytes": profile_path.stat().st_size if profile_path.exists() else 0,
        "error_path": str(error_path.resolve()) if status == "error" and error_path.exists() else "",
    }
    if error:
        result["error"] = error
    return result
