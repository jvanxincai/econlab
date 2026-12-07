"""内置的面板回归示例：企业—年份数据，合作研发对创新产出的影响。

存在的意义是让「面板回归」这条路径不需要用户先有数据就能跑通，并且刻意做成
真实数据会有的样子：

* 合作研发**不是**随机分配的（能力强的企业更倾向合作），所以被遗漏的能力会同时
  进入解释变量与因变量——这正是固定效应要处理的问题；
* 有一个真实起作用的**机制**（研发人员占比），a、b 两条路径都不为零；
* 有一个外生的**政策冲击**（试点企业 × 2013 年），让 DID、事件研究、安慰剂都能
  跑出可解释的结果，而不是噪声；
* 有一个可用的**工具变量**（同技术领域其他企业的合作率），2SLS 的第一阶段很强。

同时写出用户视角的原始列名（中文表头），再调用 ``prepare_generic.build`` 整理，
因此示例与"上传自己的数据"走的是完全同一段整理代码。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from econlab.design import Design  # noqa: E402
from prepare_generic import build  # noqa: E402

N_FIRMS = 2500
YEARS = list(range(2008, 2018))
POLICY_YEAR = 2013


def raw() -> pd.DataFrame:
    rng = np.random.default_rng(20261108)
    tech = rng.integers(1, 21, N_FIRMS)
    ability = rng.normal(0, 1, N_FIRMS)
    soe = rng.binomial(1, 0.22, N_FIRMS)
    east = rng.binomial(1, 0.55, N_FIRMS)
    base_size = rng.normal(5.0, 1.1, N_FIRMS) + 0.3 * ability
    # 试点资格与能力弱相关（地方政府倾向挑"够格"的企业），但作用只在 2013 年后出现
    pilot = (rng.random(N_FIRMS) < 1 / (1 + np.exp(-(-0.6 + 0.45 * ability)))).astype(int)

    year_fe = {y: v for y, v in zip(YEARS, rng.normal(0, 0.12, len(YEARS)))}
    tech_fe = {t: v for t, v in zip(range(1, 21), rng.normal(0, 0.10, 20))}
    # 技术领域×年度的共同冲击：只影响合作倾向，不进入创新质量方程。
    # 它让"同行合作均值"成为一个可用的工具变量——相关性与排除限制同时成立，
    # 2SLS 因此应该估回接近真实系数的值，而不是一个符号相反的怪数。
    shock = {(t, y): float(rng.normal(0, 1)) for t in range(1, 21) for y in YEARS}

    rows = []
    for i in range(N_FIRMS):
        for y in YEARS:
            size = base_size[i] + 0.05 * (y - YEARS[0]) + rng.normal(0, 0.12)
            age = y - 1990 - int(rng.integers(0, 8))
            post = int(y >= POLICY_YEAR)
            rd = max(0.0, 0.6 * (size - 4) + 0.8 * ability[i] + rng.normal(0, 0.4))
            # 合作研发：能力越强、研发越多越可能合作 —— 内生性就在这里
            p = 1 / (
                1
                + np.exp(
                    -(
                        -1.4
                        + 0.55 * ability[i]
                        + 0.35 * rd
                        + 0.18 * (size - 5)
                        + 0.35 * pilot[i] * post
                        + 0.60 * shock[(int(tech[i]), y)]
                    )
                )
            )
            coop = int(rng.random() < p)
            # 中介：合作研发会提高研发人员占比，而研发人员占比又推高创新质量
            rd_share = 1 / (1 + np.exp(-(-0.9 + 0.55 * coop + 0.25 * (size - 5) + 0.3 * ability[i] + rng.normal(0, 0.5))))
            quality = (
                0.18 * coop
                + 0.55 * (rd_share - 0.35)
                + 0.45 * ability[i]
                + 0.16 * rd
                + 0.05 * size
                - 0.01 * age
                + 0.13 * pilot[i] * post
                + year_fe[y]
                + tech_fe[tech[i]]
                + rng.normal(0, 0.40)
            )
            citations = (
                0.15 * coop
                + 0.40 * ability[i]
                + 0.12 * rd
                + year_fe[y]
                + tech_fe[tech[i]]
                + rng.normal(0, 0.5)
            )
            breadth = max(0, int(rng.poisson(0.7 + 2.2 * coop)))
            rows.append(
                {
                    "企业编号": i + 1,
                    "年份": y,
                    "技术领域": int(tech[i]),
                    "合作研发": coop,
                    "创新质量": round(float(quality), 4),
                    "被引次数对数": round(float(citations), 4),
                    "研发人员占比": round(float(np.clip(rd_share, 0.02, 0.95)), 4),
                    "合作广度": breadth,
                    "企业规模": round(float(size), 4),
                    "企业年龄": int(max(age, 1)),
                    "研发强度": round(float(rd), 4),
                    "国有企业": int(soe[i]),
                    "东部地区": int(east[i]),
                    "试点企业": int(pilot[i]),
                    "员工人数": int(max(30, round(np.exp(size) * rng.uniform(0.8, 1.2)))),
                }
            )
    df = pd.DataFrame(rows)

    # 工具变量：同技术领域、同年度**其他**企业的合作率。
    # 与本企业的合作决策相关（同行动向），但不直接进入本企业的创新质量方程。
    grp = df.groupby(["技术领域", "年份"])["合作研发"]
    total, count = grp.transform("sum"), grp.transform("count")
    df["同行合作均值"] = ((total - df["合作研发"]) / (count - 1)).round(4)
    return df


def default_design() -> Design:
    return Design(
        kind="panel",
        outcome="创新质量",
        key=["合作研发"],
        controls=["企业规模", "企业年龄", "研发强度"],
        fe=["企业编号", "年份", "技术领域"],
        cluster="企业编号",
        mediators=["研发人员占比"],
        het=[
            {"var": "国有企业", "mode": "binary", "labels": ["国有", "非国有"]},
            {"var": "东部地区", "mode": "binary", "labels": ["东部", "中西部"]},
            {"var": "企业年龄", "mode": "median", "labels": ["成熟企业", "年轻企业"]},
        ],
        robust=[
            {"kind": "winsor"},
            {"kind": "alt", "var": "被引次数对数"},
            {"kind": "replace_key", "var": "合作广度"},
            {"kind": "lag", "order": 1},
            {"kind": "subsample_year", "year_min": 2010, "year_max": 2016},
            {"kind": "iv", "var": "同行合作均值"},
        ],
        alt_outcome="被引次数对数",
        did={"enabled": True, "treat": "试点企业", "policy_year": POLICY_YEAR,
             "event_window": 3, "placebo": 40},
    )


def _from_run(df: pd.DataFrame, base: Design) -> Design:
    """若本次运行带了 design.json，就用用户选的变量重建设定（列不存在的回退到默认）。"""
    path = os.environ.get("ECONLAB_DESIGN")
    if not path or not Path(path).exists():
        return base
    user = Design.load(Path(path))
    cols = set(df.columns)

    def keep(items) -> list[str]:
        return [c for c in items if c in cols]

    het = []
    for spec in user.het_specs():
        if spec["var"] in cols:
            het.append({**spec, "var": spec["var"]})
    robust = []
    for spec in user.robust_specs():
        if spec["kind"] in {"winsor", "lag"} or (spec.get("var") in cols) or spec["kind"] == "subsample_year":
            robust.append(spec)
    did = user.did_spec
    if did["enabled"] and did["treat"] not in cols:
        did = {**did, "enabled": False}

    design = Design(
        kind="panel",
        outcome=user.outcome if user.outcome in cols else base.outcome,
        key=keep(user.key) or base.key,
        controls=keep(user.controls),
        fe=keep(user.fe),
        cluster=user.cluster if user.cluster in cols else base.cluster,
        weight=user.weight if user.weight in cols else None,
        mediators=keep(user.mediators),
        het=het,
        groups=keep(user.groups),
        robust=robust,
        alt_outcome=user.alt_outcome if user.alt_outcome in cols else None,
        did=did,
        year_min=user.year_min,
        year_max=user.year_max,
    )
    return design


def main() -> int:
    df = raw()
    design = _from_run(df, default_design())
    panel, info = build(df, design)
    out_dir = Path(__file__).resolve().parent / "data"
    if os.environ.get("ECONLAB_PANEL"):
        out_dir = Path(os.environ["ECONLAB_PANEL"]).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_dir / "panel.csv", index=False, float_format="%.6f")
    (out_dir / "panel_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    # 示例的默认设定也落盘：前端「填入推荐设定」与 /api/demo 都读它，
    # 免得页面里再抄一份默认值，改了一处忘另一处。跑真实任务时不写，
    # 否则会和 run 自己的 design.json 混淆。
    if not os.environ.get("ECONLAB_PANEL"):
        (out_dir / "design.json").write_text(
            json.dumps(design.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"[demo] {len(panel)} 行 × {panel.shape[1]} 列 -> {out_dir / 'panel.csv'}")
    print(f"[demo] 变量 {list(info['labels'].values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
