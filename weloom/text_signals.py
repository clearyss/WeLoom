from __future__ import annotations


MICRO_STYLE_TEXTS = {
    "?",
    "？",
    "!",
    "！",
    "6",
    "y",
    "n",
    "k",
    "嗯",
    "啊",
    "哦",
    "噢",
    "额",
    "呃",
    "欸",
    "诶",
    "草",
    "乐",
    "好",
    "行",
    "对",
}


def is_meaningful_micro_text(text: str) -> bool:
    value = str(text or "").strip()
    if not value or len(value) > 1:
        return False
    return value in MICRO_STYLE_TEXTS or value.lower() in MICRO_STYLE_TEXTS
