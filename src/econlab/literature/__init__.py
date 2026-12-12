"""文献工具：检索候选文献 + 核验元数据。

只处理「条目是否存在、元数据是否对得上」，不判断正文观点是否真的出自该文献。
两者都不改动论文生成链；结果单独落盘，供人工复核。
"""

from .verify import (
    BibEntry,
    VerifyReport,
    parse_bibliography,
    verify_bibliography,
    write_report,
)
from .search import SearchHit, hits_to_bibliography, search_topics, topics_from_run

__all__ = [
    "BibEntry",
    "VerifyReport",
    "SearchHit",
    "parse_bibliography",
    "verify_bibliography",
    "write_report",
    "search_topics",
    "topics_from_run",
    "hits_to_bibliography",
]
