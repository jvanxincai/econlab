"""What the user tells the system before a run — the "研究设定".

Nothing here is machinery: it is the policy name, the year it starts, what the
outcome and the mediator mean, and whether the panel has a known truth. The
prose templates interpolate these fields, so the same pipeline can write about a
different policy on a different panel without touching code.

``has_truth`` is the field that changes the *shape* of the paper. A synthetic
benchmark can be scored against a known ATT; a user-uploaded panel cannot, so
sentences that compare an estimate with truth are dropped rather than faked.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any


@dataclass
class Study:
    # -- identity ---------------------------------------------------------
    title: str = "地方产业政策与居民收入：基于地级市面板的双重差分估计"
    keywords: str = "产业政策；双重差分；双向固定效应；事件研究；劳动供给"

    # -- the policy -------------------------------------------------------
    policy_name: str = "地方产业扶持政策"
    policy_year: int = 2014
    policy_issuer: str = "中央层面"
    policy_tools: str = "税收减免、用地指标倾斜、专项补贴与融资支持"
    treatment_desc: str = "所在地区是否被政策覆盖"

    # -- the variables ----------------------------------------------------
    outcome_label: str = "家庭人均收入对数"
    outcome_short: str = "收入"
    mediator_label: str = "劳动供给指数"
    mediator_short: str = "劳动供给"
    unit_label: str = "家庭"
    cluster_label: str = "家庭"

    # -- the data ---------------------------------------------------------
    data_source: str = "synthetic"  # synthetic | upload
    dataset_id: str | None = None
    sample_desc: str = ""
    has_truth: bool = True
    truth_att: float | None = None

    # -- provenance, filled by the prepare step ---------------------------
    n_units: int | None = None
    n_years: int | None = None
    year_min: int | None = None
    year_max: int | None = None
    n_obs: int | None = None
    mapping: dict[str, str] = field(default_factory=dict)
    dropped_tables: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Study":
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Study":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def with_truth(self, att: float | None) -> "Study":
        return replace(self, has_truth=att is not None, truth_att=att)

    # -- derived prose fragments ------------------------------------------
    @property
    def post_phrase(self) -> str:
        return f"{self.policy_year} 年及以后"

    @property
    def sample_phrase(self) -> str:
        if self.sample_desc:
            return self.sample_desc
        bits: list[str] = []
        if self.n_units:
            bits.append(f"{self.n_units:,} 个{self.unit_label}".replace(",", r"\,"))
        if self.n_years:
            rng = f"（{self.year_min}—{self.year_max}）" if self.year_min and self.year_max else ""
            bits.append(f"{self.n_years} 个年度{rng}")
        return "、".join(bits) if bits else f"{self.unit_label}层面的面板数据"

    @property
    def truth_phrase(self) -> str:
        return f"{self.truth_att:.3f}" if self.truth_att is not None else "—"

    @property
    def data_note(self) -> str:
        if self.data_source == "upload":
            return "作者自行整理的面板数据"
        return "按已知数据生成过程构造的合成面板"

    @property
    def tagline(self) -> str:
        # B 定位：合成数据在首页显著标注"演示数据"，与数据来源自动切换。
        if self.data_source == "synthetic" or self.has_truth:
            return "演示数据：本文使用合成面板，结论用于展示估计流程而非评价真实政策"
        return "数据由作者提供，正文数字全部由估计结果生成"
