"""实证组件中枢：把「要做什么」翻成「调动哪些组件」。

七个组件对应 estimate_generic.py 里已有的七个独立估计函数，各自写自己的
results JSON。本模块只做调度决策，不执行任何估计：

* 输入可以是显式组件 id（表单勾选 / brief 解析），也可以是一句中文；
* 说「完整论文」→ 全部组件；说「只做异质性」→ 目标组件 + 它的依赖底座；
* 输出一张执行清单（调动 / 跳过 / 原因），回执给用户核对。

依赖不是纯并联：异质性、稳健性、机制要以基准回归为参照，所以单跑它们时
中枢会隐式补上 C1。C6 的静态 DID 与安慰剂检验绑成一个组件，内部有依赖。
纯标准库，Web 进程可直接调用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 组件表：id -> 元数据。tables 是它在 results/ 里产出的文件前缀。
# requires 是"要跑它就必须先跑"的底座，不是软建议。
@dataclass(frozen=True)
class Component:
    id: str
    name: str
    tables: tuple[str, ...]
    requires: tuple[str, ...]
    keywords: tuple[str, ...]
    hint: str


COMPONENTS: dict[str, Component] = {
    "C7": Component(
        "C7", "描述统计", ("T1",), (),
        ("描述统计", "描述性", "描述", "统计摘要", "概况", "数据概览"),
        "全样本描述与分组比较",
    ),
    "C1": Component(
        "C1", "基准回归", ("T2",), (),
        ("基准回归", "基准", "主回归", "主设定", "四列递进"),
        "混合 OLS → 加控制 → 加固定效应 → 换聚类",
    ),
    "C2": Component(
        "C2", "口径一致性", ("T9",), ("C1",),
        ("口径一致性", "一致性", "标准误口径", "聚类口径", "推断口径", "口径对照", "稳健标准误"),
        "不同标准误/聚类口径下的系数对照",
    ),
    "C3": Component(
        "C3", "异质性分析", ("T3",), ("C1",),
        ("异质性", "分组", "分样本", "按东中西部", "按地区", "按所有制"),
        "按 0/1、中位数、多分类取值分组",
    ),
    "C4": Component(
        "C4", "稳健性检验", ("T4",), ("C1",),
        ("稳健性", "稳健", "缩尾", "替换核心解释变量", "替换因变量", "滞后", "工具变量", "2SLS", "加权", "分位数"),
        "替换变量/缩尾/滞后/IV/加权/分位数等",
    ),
    "C5": Component(
        "C5", "中介机制", ("T6",), ("C1",),
        ("中介", "机制", "传导", "作用渠道", "三步法", "Sobel"),
        "三步法 + Sobel/Goodman/Aroian + Bootstrap",
    ),
    "C6": Component(
        "C6", "双重差分", ("T7", "T8", "F2"), (),
        ("双重差分", "DID", "did", "政策冲击", "政策评估", "事件研究", "平行趋势", "安慰剂"),
        "静态 DID + 事件研究 + 安慰剂检验",
    ),
}

# 执行顺序：底座在前，其余按论文章节顺序。
ORDER = ("C7", "C1", "C2", "C3", "C4", "C5", "C6")
BASE = "C1"  # 单模块模式下异质性/稳健性/机制的隐式底座

_FULL_WORDS = ("完整论文", "完整实证", "全部", "整套", "全套", "完整分析", "全流程")


@dataclass
class ExecutionPlan:
    """本次执行清单：调动哪些、跳过哪些、为什么。"""

    components: list[str] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    mode: str = "full"           # full | single
    receipt: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "components": self.components,
            "names": [COMPONENTS[c].name for c in self.components],
            "tables": [t for c in self.components for t in COMPONENTS[c].tables],
            "skipped": self.skipped,
            "mode": self.mode,
            "receipt": self.receipt,
        }


def detect(text: str) -> list[str]:
    """从一句话里识别组件 id；识别不出返回空列表。

    「完整论文」类措辞优先，直接返回全部组件。其余按关键词命中，
    顺序固定按 ORDER，不随句子先后变化，方便复现。
    """
    low = (text or "").lower()
    if any(w in low for w in _FULL_WORDS):
        return list(ORDER)
    hits: list[str] = []
    for cid in ORDER:
        if any(k.lower() in low for k in COMPONENTS[cid].keywords):
            hits.append(cid)
    return hits


def _closure(ids: list[str]) -> list[str]:
    """依赖闭包 + 固定排序：要跑 C3 就必有 C1。"""
    want = set(ids)
    changed = True
    while changed:
        changed = False
        for cid in list(want):
            for dep in COMPONENTS[cid].requires:
                if dep not in want:
                    want.add(dep)
                    changed = True
    return [c for c in ORDER if c in want]


def _design_skips(design: dict | None) -> dict[str, str]:
    """设计里没启用/没配置某组件时，给出跳过原因。"""
    d = design or {}
    out: dict[str, str] = {}
    if not (d.get("het") or []):
        out["C3"] = "设计里没有分组变量"
    if not (d.get("robust") or []):
        out["C4"] = "设计里没有稳健性设定"
    if not (d.get("mediators") or []):
        out["C5"] = "设计里没有中介变量"
    did = d.get("did") or {}
    if not did.get("enabled"):
        out["C6"] = "设计未启用 DID"
    return out


def resolve(
    text: str = "",
    components: list[str] | None = None,
    design: dict | None = None,
) -> ExecutionPlan:
    """生成执行清单。

    components 显式给定时以其为准（表单勾选 / brief 解析），否则从 text 识别。
    两者都没有时：有研究设计就按设计里配置了哪些分析来跑，仍跑不出就全跑。
    """
    invalid = [c for c in (components or []) if c not in COMPONENTS]
    if invalid:
        raise ValueError("未知组件：" + "、".join(invalid))

    explicit = [c for c in (components or []) if c in COMPONENTS]
    detected = detect(text)
    if explicit:
        chosen = explicit
        mode = "single" if set(explicit) != set(ORDER) else "full"
        basis = "表单勾选"
    elif detected:
        chosen = detected
        mode = "full" if set(chosen) == set(ORDER) else "single"
        basis = "文字识别"
    else:
        # 没说要做什么：按设计里实际配置了哪些可选分析来定
        configured = []
        d = design or {}
        if d.get("het"):
            configured.append("C3")
        if d.get("robust"):
            configured.append("C4")
        if d.get("mediators"):
            configured.append("C5")
        if (d.get("did") or {}).get("enabled"):
            configured.append("C6")
        chosen = list(ORDER) if not configured else configured
        mode = "full" if not configured else "single"
        basis = "按研究设计推断"

    plan = ExecutionPlan(mode=mode)
    plan.receipt.append({"source": basis, "field": "components", "value": ", ".join(chosen), "status": "intent"})

    disabled = _design_skips(design)
    expanded = _closure(chosen)
    for cid in ORDER:
        if cid in expanded:
            if cid in disabled and cid not in chosen:
                # 依赖闭包补进来的组件若设计也没配，说明链路不完整，照跑但记提示
                plan.receipt.append({
                    "source": "依赖补齐", "field": "components", "value": cid,
                    "status": "dependency", "note": "底座未在设计里单独配置，为保证参照口径仍执行",
                })
            plan.components.append(cid)
        else:
            reason = disabled.get(cid) or "未在你的指令中"
            plan.skipped.append({"id": cid, "name": COMPONENTS[cid].name, "reason": reason})
    return plan


def by_table(table_id: str) -> str | None:
    """T2_c3 -> C1，供速览 writer 反查组件。"""
    stem = table_id.split("_", 1)[0]
    for cid, comp in COMPONENTS.items():
        if stem in comp.tables:
            return cid
    return None
