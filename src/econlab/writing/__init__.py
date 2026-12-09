"""证据约束下的学术写作层：保真契约、确定性门禁、分章节写作。"""

from .anti_ai import AI_TELL_PATTERNS, audit, format_findings
from .contracts import (
    BANNED_PHRASES,
    CLAIM_STRENGTH,
    LockedZone,
    SourcePolicy,
    extract_locked,
    max_allowed_strength,
)
from .guard import guard, write_report
from .writer import make_writer
from .integrate import enhance

__all__ = [
    "AI_TELL_PATTERNS",
    "BANNED_PHRASES",
    "CLAIM_STRENGTH",
    "LockedZone",
    "SourcePolicy",
    "audit",
    "extract_locked",
    "format_findings",
    "max_allowed_strength",
    "guard",
    "write_report",
    "make_writer",
    "enhance",
]
