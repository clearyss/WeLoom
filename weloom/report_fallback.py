from __future__ import annotations

from typing import Any

from .config import env_int
from .utils import normalize_text, utc_now_iso


FALLBACK_ERROR_CHARS = env_int("WELOOM_FALLBACK_ERROR_CHARS", 240, minimum=1)
FALLBACK_CHUNK_CARD_CHARS = env_int("WELOOM_FALLBACK_CHUNK_CARD_CHARS", 1200, minimum=1)
FALLBACK_MERGE_REPORT_CHARS = env_int("WELOOM_FALLBACK_MERGE_REPORT_CHARS", 2500, minimum=1)
FALLBACK_PERSONA_REPORT_CHARS = env_int("WELOOM_FALLBACK_PERSONA_REPORT_CHARS", 1800, minimum=1)
FALLBACK_PERSONA_MAIN_CHARS = env_int("WELOOM_FALLBACK_PERSONA_MAIN_CHARS", 3500, minimum=1)


def build_fallback_chunk_card(
    owner_name: str,
    contact: dict[str, Any],
    chunk: dict[str, Any],
    error: Exception,
) -> str:
    return f"""## 时间范围
{chunk.get("start_time", "")} 至 {chunk.get("end_time", "")}；本分块因 API 未返回可靠结果，使用保守占位卡片。

## 我方关键事实与事件
- 待回查：本区间包含 {chunk.get("message_count", 0)} 条消息，序号 {chunk.get("start_seq", "")}-{chunk.get("end_seq", "")}，需要结合原始检索片段确认细节。

## 我方表达风格与回复策略
- 低置信：未进行模型分析，不能从本分块单独归纳“{owner_name}”风格。

## 关系结构与互动模式
- 低置信：联系人为 {contact.get("display_name", "未知联系人")}，本块仅确认存在该时间段互动。

## 风险信号与保护性信号
- 不确定：本分块未完成模型解析，不输出风险定性。

## 关键证据
- {chunk.get("start_time", "")}｜系统占位｜分块分析失败｜仅作为待回查索引。

## 生成说明
- fallback_at：{utc_now_iso()}
- error_type：{type(error).__name__}
- error_message：{normalize_text(str(error), max_chars=FALLBACK_ERROR_CHARS)}
"""


def build_fallback_person_report(
    owner_name: str,
    contact: dict[str, Any],
    stats: dict[str, Any],
    chunk_cards: list[dict[str, str]],
    error: Exception,
) -> str:
    cards = "\n\n".join(
        f"### {item['chunk_id']}\n{normalize_text(item['content'], max_chars=FALLBACK_CHUNK_CARD_CHARS)}"
        for item in chunk_cards
    )
    return f"""# 联系人关系与我方记忆报告（保守 fallback）

## 联系人概要
- 联系人：{contact.get("display_name", "未知联系人")}
- 别名：{"、".join(str(v) for v in contact.get("aliases", []) if v) or "无"}
- 原始消息数：{contact.get("raw_message_count", 0)}
- 清洗消息数：{contact.get("cleaned_message_count", 0)}
- 本人清洗消息数：{contact.get("self_cleaned_message_count", 0)}
- 时间范围：{contact.get("time_range", {}).get("start", "")} 至 {contact.get("time_range", {}).get("end", "")}
- 整体置信度：低；最终合并 API 未返回可靠结果。

## 我方长期记忆
- 只能确认“{owner_name}”与该联系人存在上述时间范围内的聊天记录。
- 具体事件、关系标签、情绪变化需回查分块卡片或原始检索片段。

## 我方表达风格
- 不从 fallback 报告做稳定风格定性；聊天时优先使用相似对话样本和原始检索片段。

## 关系时间线
{cards or "- 没有可用分块卡片。"}

## 关系假设排序
- 信息不足 / 待回查：70。支持：存在聊天记录；反证/不足：缺少最终模型合并。
- 普通朋友或事务互动：20。支持：仅凭消息存在可作低置信候选；不足：缺少事件证据。
- 其他混合关系：10。支持：无法排除；不足：证据不足。

## 互动风险与保护性信号
- 不输出高风险判断；如用户询问具体事件，必须回查原始相关记忆片段。

## 后续聊天可用提醒
- 提到此人时可以确认有聊天记录和大致消息量。
- 具体关系、事件、承诺、冲突不要说死，优先说“我印象里/不太确定”。

## 生成说明
- fallback_at：{utc_now_iso()}
- stats：{stats}
- error_type：{type(error).__name__}
- error_message：{normalize_text(str(error), max_chars=FALLBACK_ERROR_CHARS)}
"""


def build_fallback_merge_report(
    owner_name: str,
    title: str,
    reports: list[dict[str, str]],
    error: Exception,
) -> str:
    body = "\n\n".join(
        f"## {item['title']}\n来源：{item['path']}\n\n{normalize_text(item['content'], max_chars=FALLBACK_MERGE_REPORT_CHARS)}"
        for item in reports
    )
    return f"""# {owner_name} 长期记忆融合报告（保守 fallback）

## 融合报告概要
- 标题：{title}
- 输入报告数：{len(reports)}
- 置信度：中低；本轮融合 API 未返回可靠结果，采用保守拼合。

## 我方全局长期事实与背景
- 仅综合下列输入报告已明确写出的事实；低置信、冲突和 fallback 内容需回查人物报告或原始检索片段。

## 重要关系与人物索引
{body}

## 聊天代理使用规则
- 主报告提供长期背景，不覆盖原始检索片段。
- 提到具体人物时仍优先注入对应人物报告。
- 对 fallback 或低置信内容必须自然表达不确定性。
"""


def build_fallback_persona_profile(
    owner_name: str,
    title: str,
    reports: list[dict[str, str]],
    error: Exception,
    main_report: str = "",
) -> str:
    body = "\n\n".join(
        f"### {item['title']}\n来源：{item['path']}\n\n{normalize_text(item['content'], max_chars=FALLBACK_PERSONA_REPORT_CHARS)}"
        for item in reports
    )
    return f"""# {owner_name}人物档案控制提示词（保守 fallback）

## 档案总览
- 标题：{title}
- 输入材料数：{len(reports)}
- 置信度：中低；人物档案模型生成失败，当前文件采用保守拼合。
- 使用原则：提到具体人物时仍优先回查原始相关片段、精准报告切块和人物报告。

## 我方稳定身份与长期背景
{normalize_text(main_report, max_chars=FALLBACK_PERSONA_MAIN_CHARS) or "- 未提供可用主报告。"}

## 说话风格控制器
- 不从 fallback 档案强行归纳新风格；聊天时优先使用相似对话样本。
- 信息不足时用自然口语表达不确定，例如“我印象里”“我不太确定”。

## 人物索引控制表
{body or "- 没有可用人物报告。"}

## 记忆使用与反幻觉规则
- 原始相关片段 > 精准报告切块 > 人物报告 > 本档案 > 主报告 > 本地画像。
- fallback 或低置信内容不能说死，必须提示待回查。

## 覆盖完整性清单
- fallback_at：{utc_now_iso()}
- error_type：{type(error).__name__}
- error_message：{normalize_text(str(error), max_chars=FALLBACK_ERROR_CHARS)}
"""
