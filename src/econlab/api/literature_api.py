"""文献检索的业务层：把 literature 模块串成一次网页请求。

职责边界
--------
- 只做编排（抽取主题 → 英译 → 检索 → 元数据核验 → bibitem → 可选观点核验）
  与结果序列化；具体检索/核验逻辑都在 ``econlab.literature``，本模块不重复实现。
- 所有网络调用集中在 ``run_search``，由 API 层放进线程池，避免阻塞事件循环。
- 缓存落在 ``runs/_literature/``（下划线开头，不会被运行列表当成一次 run）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .. import literature

# 比 CLI 更保守的限速：网页请求通常一次跑多个主题，降低 OpenAlex 429 的概率。
REQUEST_INTERVAL = 0.3
MAX_TOPICS = 12
MAX_PER_TOPIC = 10


def cache_dir() -> Path:
    """返回（并确保存在）文献工具缓存目录。"""
    from ..pipeline import RUNS

    d = Path(RUNS) / "_literature"
    d.mkdir(parents=True, exist_ok=True)
    return d


def status() -> dict[str, Any]:
    """前端展示用：能力是否就绪，避免用户点了才知道没配密钥。"""
    return {
        "available": True,
        "sources": ["OpenAlex", "Crossref"],
        "term_map_size": len(literature.TERM_MAP),
        "llm_key_set": bool(
            os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY")
        ),
        "cache_dir": str(cache_dir()),
        "note": "观点归属核验需 LLM 密钥；无密钥时按保守规则降级，不会默认通过。",
    }


def topics_for_run(run_id: str) -> dict[str, Any]:
    """从已有运行的 study/design 抽取检索主题，并给出英译预览。"""
    from ..pipeline import RUNS

    run = Path(RUNS) / run_id
    if not run.exists():
        raise FileNotFoundError(f"run {run_id} not found")
    raw = literature.topics_from_run(run)
    return {
        "run_id": run_id,
        "topics": raw,
        "translated": literature.translate_topics(raw),
    }


def run_search(
    *,
    topics: list[str] | None = None,
    run_id: str | None = None,
    per_topic: int = 5,
    translate: bool = True,
    use_crossref: bool = True,
    do_verify: bool = True,
    do_attribution: bool = False,
) -> dict[str, Any]:
    """执行完整的检索流水线，返回可直接渲染的结构化结果。

    参数语义与 CLI ``scripts/search_references.py`` 保持一致；网页端默认
    开启英译与元数据核验，观点归属核验默认关闭（需额外 LLM 与摘要请求）。
    """
    from ..pipeline import RUNS

    raw = [t.strip() for t in (topics or []) if t and t.strip()]
    if not raw and run_id:
        run = Path(RUNS) / run_id
        if not run.exists():
            raise FileNotFoundError(f"run {run_id} not found")
        raw = literature.topics_from_run(run)
    if not raw:
        raise ValueError("请至少输入一个检索主题，或选择一个已有运行以抽取主题")

    raw = raw[:MAX_TOPICS]
    # 显式英译后再检索：既保证检索用的是英文词，也把对照展示给用户。
    search_terms = literature.translate_topics(raw) if translate else list(raw)
    per_topic = max(1, min(int(per_topic or 5), MAX_PER_TOPIC))

    cache = cache_dir()
    hits = literature.search_topics(
        search_terms,
        cache_path=str(cache / "search.json"),
        use_crossref=use_crossref,
        per_topic=per_topic,
        interval=REQUEST_INTERVAL,
        translate=False,  # 上面已显式翻译，避免二次翻译
    )

    verification: dict[str, Any] | None = None
    status_by_key: dict[str, str] = {}
    verified_hits = hits
    if do_verify:
        report = literature.verify_bibliography(
            [h.entry for h in hits],
            cache_path=str(cache / "verify.json"),
            use_crossref=use_crossref,
            interval=REQUEST_INTERVAL,
        )
        verification = report.to_dict()
        # 核验状态单独维护：返回给前端的 hits 里合并 status，
        # 不污染 SearchHit dataclass（它的 to_dict 不含该字段）。
        status_by_key = {r["key"]: r.get("status", "") for r in report.results}
        ok = {k for k, s in status_by_key.items() if s == "verified"}
        verified_hits = [h for h in hits if h.entry.key in ok]

    attribution: dict[str, Any] | None = None
    if do_attribution:
        if not run_id:
            attribution = {
                "summary": {},
                "results": [],
                "notes": ["观点归属核验需要选择一个已生成论文的运行（读取其正文与引用）。"],
            }
        else:
            tex_path = Path(RUNS) / run_id / "paper" / "main.tex"
            if tex_path.exists():
                tex = tex_path.read_text(encoding="utf-8", errors="replace")
                entries = literature.parse_bibliography(tex)
                rep = literature.verify_attribution(
                    tex, entries,
                    cache_path=str(cache / "abstract.json"),
                    interval=REQUEST_INTERVAL,
                )
                attribution = rep.to_dict()
            else:
                attribution = {
                    "summary": {},
                    "results": [],
                    "notes": [f"运行 {run_id} 没有 main.tex，无法做观点归属核验。"],
                }

    hit_dicts = [h.to_dict() for h in hits]
    if status_by_key:
        for item in hit_dicts:
            item["status"] = status_by_key.get(item["key"], "")

    return {
        "topics": raw,
        "search_terms": search_terms,
        "translated": bool(translate),
        "count": len(hits),
        "hits": hit_dicts,
        "verified_count": len(verified_hits),
        "verified_keys": [h.entry.key for h in verified_hits],
        "verification": verification,
        "attribution": attribution,
        "bibtex": literature.hits_to_bibliography(verified_hits),
        "note": "元数据核验只证明条目存在且字段相符；观点是否真出自该文献需人工查原文确认。",
    }
