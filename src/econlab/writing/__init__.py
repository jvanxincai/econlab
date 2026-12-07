"""证据约束下的学术写作层：保真契约、确定性门禁、分章节写作。"""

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
    "BANNED_PHRASES",
    "CLAIM_STRENGTH",
    "LockedZone",
    "SourcePolicy",
    "extract_locked",
    "max_allowed_strength",
    "guard",
    "write_report",
    "make_writer",
    "enhance",
]
