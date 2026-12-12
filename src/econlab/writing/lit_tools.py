"""写作层的文献检索工具：供 LLM 在改写文献相关章节时自主调用。

设计边界
--------
- 这是**写作链内部能力**，不是前台功能：由 writer 通过 OpenAI tools 协议暴露给 LLM，
  LLM 判断需要真实文献支撑时才调用；前台页面不感知其存在。
- 检索复用 ``econlab.literature``（OpenAlex/Crossref + 核验 + 中文英译），
  绝不自己实现第二套网络逻辑。
- 每个工具返回的文献都带一个**受控的 cite key**和对应 bibitem：LLM 只能在正文里
  用工具给出的 key，writer 的保真校验据此放行，integrate 据此补齐参考文献表。
- 网络/限流失败时返回空清单并附原因，让 LLM 退回"既有研究泛指"，绝不编造文献。

关于 cite key
-------------
工具返回的 key 形如 ``cohen1990``（来自检索模块的 generated_key，已做去重）。
它与初稿自带的固定键共存：初稿键保持不动，工具键是**新增**且必须在文末出现。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# OpenAI tools 协议下的工具定义（function calling）。
SEARCH_LITERATURE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_literature",
        "description": (
            "检索真实学术文献。当你需要对某个学术观点引用真实文献、而初稿里没有"
            "现成的引用键时调用。返回每篇文献的 cite 键、作者年份、题名、期刊与"
            "一句话要点——你只能在正文用返回的 cite 键写 \\cite{键}，不得自造键。"
            "若不需要补充文献，就不要调用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "检索主题（中文或英文），中文会自动转英以提升召回",
                },
                "per_topic": {
                    "type": "integer",
                    "description": "每个主题取几条候选（1-5）",
                    "default": 3,
                },
            },
            "required": ["topics"],
        },
    },
}


@dataclass
class LiteratureToolResult:
    """一次工具调用的结果：给 LLM 看的文本 + 需要补进参考文献表的 bibitem。"""

    content: str                       # 作为 tool message 返回给 LLM 的文本
    cite_keys: set[str] = field(default_factory=set)        # 工具提供的合法键
    bibitems: dict[str, str] = field(default_factory=dict)  # key -> \bibitem{...} 文本


def _bibitem_for(entry: Any) -> str:
    """把 BibEntry 渲染成一行与模板体例一致的 bibitem。"""
    authors = ", ".join(entry.authors) if entry.authors else "Unknown"
    head = f"\\bibitem{{{entry.key}}} {authors} ({entry.year})."
    body = f"{entry.title}."
    if entry.journal:
        tail = f"\\emph{{{entry.journal}}}"
        if entry.volume:
            tail += f", {entry.volume}"
            if entry.issue:
                tail += f"({entry.issue})"
        if entry.pages:
            tail += f", {entry.pages}"
        body += " " + tail + "."
    return head + " " + body


def search_literature(
    topics: list[str],
    *,
    per_topic: int = 3,
    cache_path: str | None = None,
) -> LiteratureToolResult:
    """执行一次文献检索：候选 → 核验 → 只保留通过者。失败返回空清单不抛异常。"""
    from ..literature import hits_to_bibliography, search_topics, verify_bibliography

    topics = [str(t).strip() for t in (topics or []) if str(t).strip()][:5]
    if not topics:
        return LiteratureToolResult(content="未提供检索主题，未找到文献。")

    try:
        per_topic = max(1, min(int(per_topic or 3), 5))
        hits = search_topics(
            topics,
            per_topic=per_topic,
            translate=True,
            cache_path=cache_path,
            use_crossref=True,
        )
        if not hits:
            return LiteratureToolResult(content="检索未返回候选文献；请用「既有研究」泛指，不要编造引用。")
        report = verify_bibliography([h.entry for h in hits], cache_path=None)
        ok_keys = {r["key"] for r in report.results if r.get("status") == "verified"}
        picked = [h for h in hits if h.entry.key in ok_keys]
        if not picked:
            return LiteratureToolResult(
                content="检索到的候选文献未能通过元数据核验；请用「既有研究」泛指，不要编造引用。"
            )
    except Exception as exc:  # noqa: BLE001 - 工具失败必须降级，不能让写作链崩掉
        return LiteratureToolResult(
            content=f"文献检索暂不可用（{type(exc).__name__}）；请用「既有研究」泛指，不要编造引用。"
        )

    lines: list[str] = []
    cite_keys: set[str] = set()
    bibitems: dict[str, str] = {}
    for h in picked:
        e = h.entry
        cite_keys.add(e.key)
        bibitems[e.key] = _bibitem_for(e)
        authors = ", ".join(e.authors[:2]) if e.authors else "Unknown"
        lines.append(
            f"- \\cite{{{e.key}}}：{authors}（{e.year}）{e.title}。"
            f"{('刊于' + e.journal) if e.journal else ''}。"
        )
    content = (
        "以下是经元数据核验的真实文献。如需引用，只能用这里的 cite 键写 \\cite{键}；"
        "不要修改键名，也不要发明这里没有的键。每篇只引用与你的论述真正相关的：\n"
        + "\n".join(lines)
    )
    return LiteratureToolResult(content=content, cite_keys=cite_keys, bibitems=bibitems)


def topics_from_study(study: Any, plan: dict | None = None) -> list[str]:
    """从 study.keywords / 题目 / design 变量构造检索主题。"""
    topics: list[str] = []
    keywords = str(getattr(study, "keywords", "") or "")
    topics.extend(k.strip() for k in re.split(r"[；;，,]", keywords) if k.strip())
    title = str(getattr(study, "title", "") or "").strip()
    if title:
        topics.append(title)
    plan = plan or {}
    if isinstance(plan, dict):
        out = plan.get("outcome_label") or plan.get("outcome")
        key = plan.get("key") or []
        if out and key:
            keys = " ".join(str(k) for k in key[:2])
            topics.append(f"{keys} {out}".strip())
    seen: set[str] = set()
    result = [t for t in topics if t and not (t in seen or seen.add(t))]
    return result[:5]
