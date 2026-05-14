from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from .config import env_str
from .utils import normalize_text, utc_now_iso, write_json


PACKAGE_PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PACKAGE_TEMPLATE_PATH = PACKAGE_PROMPT_DIR / "prompt_templates.json"
DEFAULT_USER_PROMPT_DIR = Path("storage") / "prompts"
USER_TEMPLATE_FILE = "prompt_templates.json"


class PromptTemplateError(RuntimeError):
    pass


@dataclass(frozen=True)
class PromptTemplate:
    id: str
    title: str
    description: str
    content: str
    updated_at: str = ""
    customized: bool = False

    def as_dict(self, include_content: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "updated_at": self.updated_at,
            "customized": self.customized,
        }
        if include_content:
            payload["content"] = self.content
        return payload


def default_user_prompt_dir() -> Path:
    value = env_str("WELOOM_PROMPT_DIR", "").strip()
    return Path(value) if value else DEFAULT_USER_PROMPT_DIR


class PromptManager:
    def __init__(
        self,
        prompt_dir: Path | None = None,
        default_path: Path = PACKAGE_TEMPLATE_PATH,
    ):
        self.prompt_dir = prompt_dir or default_user_prompt_dir()
        self.default_path = default_path
        self.custom_path = self.prompt_dir / USER_TEMPLATE_FILE
        self._defaults = self._load_registry(default_path, customized=False)
        self._custom = self._load_registry(self.custom_path, customized=True) if self.custom_path.exists() else {}

    def list_templates(self) -> list[PromptTemplate]:
        ids = sorted(set(self._defaults) | set(self._custom))
        return [self.get(template_id) for template_id in ids]

    def get(self, template_id: str) -> PromptTemplate:
        template_id = normalize_text(template_id, max_chars=120)
        if template_id in self._custom:
            custom = self._custom[template_id]
            base = self._defaults.get(template_id)
            return PromptTemplate(
                id=template_id,
                title=custom.title or (base.title if base else template_id),
                description=custom.description or (base.description if base else ""),
                content=custom.content,
                updated_at=custom.updated_at,
                customized=True,
            )
        if template_id in self._defaults:
            return self._defaults[template_id]
        raise PromptTemplateError(f"找不到提示词模板：{template_id}")

    def render(self, template_id: str, variables: dict[str, Any] | None = None) -> str:
        template = self.get(template_id)
        values = {key: "" if value is None else str(value) for key, value in (variables or {}).items()}
        try:
            return Template(template.content).substitute(values)
        except KeyError as exc:
            raise PromptTemplateError(f"提示词模板 {template_id} 缺少变量：{exc.args[0]}") from exc
        except ValueError as exc:
            raise PromptTemplateError(f"提示词模板 {template_id} 格式错误：{exc}") from exc

    def save(self, template_id: str, content: str, title: str = "", description: str = "") -> PromptTemplate:
        template_id = normalize_text(template_id, max_chars=120)
        if not template_id:
            raise PromptTemplateError("提示词模板 id 不能为空")
        base = self._defaults.get(template_id)
        updated = PromptTemplate(
            id=template_id,
            title=normalize_text(title, max_chars=120) or (base.title if base else template_id),
            description=normalize_text(description, max_chars=500) or (base.description if base else ""),
            content=normalize_text(content),
            updated_at=utc_now_iso(),
            customized=True,
        )
        if not updated.content:
            raise PromptTemplateError("提示词内容不能为空")
        self._custom[template_id] = updated
        self._write_custom()
        return updated

    def reset(self, template_id: str) -> PromptTemplate:
        template_id = normalize_text(template_id, max_chars=120)
        if template_id not in self._defaults:
            raise PromptTemplateError(f"默认模板不存在，无法重置：{template_id}")
        if template_id in self._custom:
            del self._custom[template_id]
            self._write_custom()
        return self._defaults[template_id]

    def export_editable_defaults(self) -> Path:
        if not self.custom_path.exists():
            self._write_custom()
        return self.custom_path

    def _write_custom(self) -> None:
        data = {
            "version": 1,
            "updated_at": utc_now_iso(),
            "templates": [
                item.as_dict(include_content=True)
                for item in sorted(self._custom.values(), key=lambda value: value.id)
            ],
        }
        write_json(self.custom_path, data)

    def _load_registry(self, path: Path, customized: bool) -> dict[str, PromptTemplate]:
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            if path == self.default_path:
                raise PromptTemplateError(f"缺少默认提示词模板文件：{path}")
            return {}
        except json.JSONDecodeError as exc:
            raise PromptTemplateError(f"提示词模板 JSON 无法解析：{path}") from exc
        templates = data.get("templates") if isinstance(data, dict) else None
        if not isinstance(templates, list):
            raise PromptTemplateError(f"提示词模板文件结构错误：{path}")
        out: dict[str, PromptTemplate] = {}
        for item in templates:
            if not isinstance(item, dict):
                continue
            template_id = normalize_text(item.get("id"), max_chars=120)
            if not template_id:
                continue
            content = self._template_content(item)
            if not content:
                continue
            out[template_id] = PromptTemplate(
                id=template_id,
                title=normalize_text(item.get("title"), max_chars=120) or template_id,
                description=normalize_text(item.get("description"), max_chars=500),
                content=content,
                updated_at=normalize_text(item.get("updated_at"), max_chars=80),
                customized=customized,
            )
        return out

    def _template_content(self, item: dict[str, Any]) -> str:
        content = item.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        lines = item.get("content_lines")
        if isinstance(lines, list) and all(isinstance(line, str) for line in lines):
            return "\n".join(lines).strip()
        source = normalize_text(item.get("content_source"), max_chars=160)
        if not source:
            return ""
        source_path = (PACKAGE_PROMPT_DIR / source).resolve()
        package_root = PACKAGE_PROMPT_DIR.resolve()
        try:
            source_path.relative_to(package_root)
        except ValueError as exc:
            raise PromptTemplateError(f"提示词 source 越界：{source}") from exc
        try:
            return source_path.read_text(encoding="utf-8-sig").strip()
        except OSError as exc:
            raise PromptTemplateError(f"无法读取提示词 source：{source}") from exc


def render_prompt(template_id: str, variables: dict[str, Any] | None = None, prompt_dir: Path | None = None) -> str:
    return PromptManager(prompt_dir).render(template_id, variables)


def load_prompt(template_id: str, prompt_dir: Path | None = None) -> str:
    return PromptManager(prompt_dir).get(template_id).content
