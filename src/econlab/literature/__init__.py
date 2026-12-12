"""文献工具：检索候选 + 元数据核验 + 正文观点归属核验。

三者都不改动论文生成链；结果单独落盘，供人工复核。

- verify / attribution：判断「条目是否存在、观点是否出自该文献」，
  都是审阅信号，不是终审结论。
- search：按主题拉候选文献，中文主题自动英译以提升召回。
"""

from .verify import (
    BibEntry,
    VerifyReport,
    parse_bibliography,
    verify_bibliography,
    write_report,
)
from .search import SearchHit, hits_to_bibliography, search_topics, topics_from_run
from .terms import TERM_MAP, translate_topic, translate_topics
from .attribution import (
    AttributionReport,
    CitationClaim,
    extract_citation_claims,
    verify_attribution,
    write_attribution_report,
)

__all__ = [
    "BibEntry",
    "VerifyReport",
    "SearchHit",
    "AttributionReport",
    "CitationClaim",
    "parse_bibliography",
    "verify_bibliography",
    "write_report",
    "search_topics",
    "topics_from_run",
    "translate_topic",
    "translate_topics",
    "TERM_MAP",
    "hits_to_bibliography",
    "extract_citation_claims",
    "verify_attribution",
    "write_attribution_report",
]
