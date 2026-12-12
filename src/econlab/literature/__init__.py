"""文献元数据核验：对论文 bibliography 中的条目做外部数据库比对。

只核验「条目是否存在、元数据是否对得上」，不判断正文观点是否真的出自该文献。
不改动论文生成链；核验结果单独落盘，供人工复核。
"""

from .verify import (
    BibEntry,
    VerifyReport,
    parse_bibliography,
    verify_bibliography,
    write_report,
)

__all__ = [
    "BibEntry",
    "VerifyReport",
    "parse_bibliography",
    "verify_bibliography",
    "write_report",
]
