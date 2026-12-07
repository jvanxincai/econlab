"""研究设计：用户在页面上对模型说的话。

一个 DID 模板回答不了"因变量是谁、控制哪些变量、放哪些固定效应"。这一层把这些
选择显式化，并分成三档：

* **必做**（``outcome`` / ``key`` / ``controls`` / ``fe`` / ``cluster``）
  描述性统计与逐列 OLS —— 任何一份面板数据都该先看这两样；
* **按研究目的选择**（``mediators`` 机制、``did`` 双重差分）
  只有当研究问题本身需要时才做，因此带开关；
* **按数据结构选择**（``het`` 异质性、``robust`` 稳健性）
  每一项都指向一个具体列或一个具体样本条件，预设选项之外允许用户自己写。

三种 ``kind``：

* ``panel``  面板/截面回归，y ~ key + controls | FE，逐列加控制与固定效应；
* ``did``    一次性政策冲击的双重差分，走 ``fx/hdfe_two_way`` 那套已知真值的脚本。

字段里存的是**用户原始列名**。整理成分析面板时由 ``prepare_generic.py`` 转成合法标识符，
并把映射写进 ``panel_info.json``，下游一律用整理后的名字。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RESERVED = {"C", "I", "np", "log", "exp", "if", "in", "for", "True", "False", "None"}

# 无 ASCII 字母的列名（中文、纯数字编码）没有可用的缩写，退回按角色编号：
# y / k1 / x1 / fe1，公式因此仍然可读，原始名称只活在 labels 里。
ROLE_STEM = {
    "outcome": "y",
    "key": "k",
    "control": "x",
    "fe": "fe",
    "group": "g",
    "cluster": "cluster",
    "weight": "w",
    "alt_outcome": "y2",
    "mediator": "m",
    "instrument": "iv",
    "aux": "z",
    "time": "t",
}

# 稳健性检验的类型清单。前端据此渲染勾选项，估计层据此决定怎么改设定。
# ``needs`` 说明这一类需要用户再指一列（或一个样本条件）。
ROBUST_KINDS: dict[str, dict[str, Any]] = {
    "winsor": {
        "label": "分位缩尾",
        "needs": None,
        "hint": "对因变量与核心解释变量做 1%/99% 缩尾，排除极端值驱动",
    },
    "alt": {
        "label": "替换因变量",
        "needs": "column",
        "hint": "换一个度量同一构念的指标重估",
    },
    "replace_key": {
        "label": "替换核心解释变量",
        "needs": "column",
        "hint": "换一个度量核心解释变量的指标重估",
    },
    "lag": {
        "label": "核心解释变量滞后",
        "needs": "order",
        "hint": "用上一期取值替代当期，缓解反向因果",
    },
    "subsample_year": {
        "label": "缩短样本区间",
        "needs": "years",
        "hint": "只保留指定年份区间，排除特殊时期的影响",
    },
    "subsample": {
        "label": "自定义子样本",
        "needs": "condition",
        "hint": "按任意列与条件筛选样本，例如剔除直辖市、只留制造业",
    },
    "iv": {
        "label": "两阶段最小二乘（2SLS）",
        "needs": "column",
        "hint": "指定工具变量，用 2SLS 重估；同时报告第一阶段 F 值与弱工具判断",
    },
    "weight": {
        "label": "加权估计",
        "needs": "optional_column",
        "hint": "按规模等权重重估；留空则用设定里的权重变量",
    },
    "quadratic": {
        "label": "平方项（非线性）",
        "needs": None,
        "hint": "在主设定里加入核心解释变量的平方项，检查效应是否随取值变化（表里多一行）",
    },
    "quantile": {
        "label": "分位数回归",
        "needs": "none_or_quantiles",
        "hint": "在 25%、50%、75% 分位点分别重估，看效应是否只在分布某一段成立",
    },
}

# 异质性的切分方式。binary / median / mean 不需要额外参数，cut 需要阈值。
HET_MODES: dict[str, str] = {
    "binary": "按 0/1 取值分组",
    "median": "按中位数分高低",
    "mean": "按均值分高低",
    "cut": "按指定阈值分高低",
    "values": "按取值逐组划分（如东/中/西）",
}

# 内置示例数据里可以直接认出来的常见分组维度（前端用来预勾选，认不出就退回全部列）
HET_PRESETS = ("产权性质", "行业特征", "企业规模", "地域特征")


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [x.strip() for x in value.replace("，", ",").split(",") if x.strip()]
    return [str(x).strip() for x in value if str(x).strip()]


@dataclass
class Design:
    kind: str = "panel"

    # -- 必做：描述统计 + 逐列 OLS -----------------------------------------
    outcome: str | None = None
    outcome_label: str = ""
    key: list[str] = field(default_factory=list)
    key_labels: dict[str, str] = field(default_factory=dict)
    controls: list[str] = field(default_factory=list)
    fe: list[str] = field(default_factory=list)
    cluster: str | None = None
    weight: str | None = None
    year_min: int | None = None
    year_max: int | None = None

    # -- 选择性：机制 -------------------------------------------------------
    mediators: list[str] = field(default_factory=list)

    # -- 选择性：异质性 -----------------------------------------------------
    # 每项 {"var": 列名, "mode": binary|median|mean|cut, "cut": 1.0, "labels": ["高","低"]}
    het: list[dict] = field(default_factory=list)
    # 旧字段：只支持 0/1 分组。新代码会把它们并进 het，保留是为了读旧 design.json
    groups: list[str] = field(default_factory=list)

    # -- 选择性：稳健性 -----------------------------------------------------
    # 每项 {"kind": ROBUST_KINDS 的键, "var": 列名, "order": 1, "year_min":.., "op": "==", "value": ..}
    robust: list[dict] = field(default_factory=list)
    alt_outcome: str | None = None

    # -- 选择性：双重差分 ---------------------------------------------------
    # {"enabled": bool, "treat": 处理组指示列, "policy_year": 2014,
    #  "event_window": 4, "placebo": 50}
    did: dict = field(default_factory=dict)

    # DID 固定协议（kind="did"）用
    policy_year: int = 2014

    # -- 序列化 -------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "Design":
        if not data:
            return cls()
        known = set(cls.__dataclass_fields__)
        clean = {k: v for k, v in data.items() if k in known}
        for name in ("key", "controls", "fe", "groups", "mediators"):
            if isinstance(clean.get(name), str):
                clean[name] = _as_list(clean[name])
        for name in ("het", "robust"):
            if isinstance(clean.get(name), dict):
                clean[name] = [clean[name]]
        if not isinstance(clean.get("did"), dict):
            clean["did"] = {}
        return cls(**clean)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Design":
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    # -- 归一化 -------------------------------------------------------------
    def het_specs(self) -> list[dict]:
        """异质性设定的统一视图：结构化 ``het`` 优先，旧 ``groups`` 兜底。"""
        out: list[dict] = []
        seen: set[str] = set()
        for item in self.het or []:
            if isinstance(item, str):
                item = {"var": item}
            var = (item or {}).get("var")
            if not var or var in seen:
                continue
            # "auto" 留给估计层判断：拿到数据才知道一列是 0/1 还是连续
            mode = (item.get("mode") or "auto").lower()
            if mode not in HET_MODES:  # 前端传了不认识的切法：退回自动，别让估计层键错
                mode = "auto"
            labels = _as_list(item.get("labels")) or ["高", "低"]
            if len(labels) == 1:
                labels = [labels[0], "其余"]
            # 多分类分组：labels 可以是任意个数，与 values 一一对应；
            # 不再截成两个，"东/中/西"三组各自成一列。
            if mode == "values":
                values = _as_list(item.get("values")) or labels
                labels = labels if len(labels) == len(values) else values
                out.append(
                    {
                        "var": var,
                        "mode": mode,
                        "cut": None,
                        "values": values,
                        "labels": labels,
                        "label": item.get("label") or var,
                    }
                )
                seen.add(var)
                continue
            out.append(
                {
                    "var": var,
                    "mode": mode,
                    "cut": item.get("cut"),
                    "labels": labels[:2],
                    "label": item.get("label") or var,
                }
            )
            seen.add(var)
        for g in self.groups:
            if g and g not in seen:
                out.append({"var": g, "mode": "binary", "cut": None, "labels": ["1", "0"], "label": g})
                seen.add(g)
        return out

    def robust_specs(self) -> list[dict]:
        """稳健性设定：去重、补默认值、丢掉不完整的项。"""
        out: list[dict] = []
        seen: set[str] = set()
        for item in self.robust or []:
            if isinstance(item, str):
                item = {"kind": item}
            kind = (item or {}).get("kind")
            if kind not in ROBUST_KINDS:
                continue
            needs = ROBUST_KINDS[kind]["needs"]
            if needs in {"column", "condition"} and not item.get("var"):
                continue
            if needs == "years" and not (item.get("year_min") or item.get("year_max")):
                continue
            key = f"{kind}:{item.get('var') or ''}:{item.get('order') or ''}:{item.get('value') or ''}"
            if key in seen:
                continue
            seen.add(key)
            spec = {"kind": kind, "var": item.get("var"), "op": item.get("op") or "==",
                    "value": item.get("value"), "order": item.get("order") or 1,
                    "year_min": item.get("year_min"), "year_max": item.get("year_max")}
            # 旧字段 alt_outcome 与 "替换因变量" 是同一件事，合并成一项避免重复估计
            if kind == "alt" and self.alt_outcome and not spec["var"]:
                spec["var"] = self.alt_outcome
            out.append(spec)
        if self.alt_outcome and not any(s["kind"] == "alt" for s in out):
            out.insert(0, {"kind": "alt", "var": self.alt_outcome, "op": "==", "value": None,
                           "order": 1, "year_min": None, "year_max": None})
        return out

    @property
    def did_spec(self) -> dict:
        d = dict(self.did or {})
        return {
            "enabled": bool(d.get("enabled")),
            "treat": d.get("treat"),
            "policy_year": int(d.get("policy_year") or self.policy_year or 2014),
            "event_window": max(1, min(10, int(d.get("event_window") or 4))),
            "placebo": max(0, min(500, int(d.get("placebo") if d.get("placebo") is not None else 50))),
        }

    # -- 全部引用到的列 -----------------------------------------------------
    def columns(self) -> list[tuple[str, str]]:
        """(原始列名, 角色) 的完整清单，按首次出现顺序去重。

        ``prepare_generic`` 只保留这里点到的列。稳健性/异质性里"临时用一下"的列
        （工具变量、替换指标、子样本条件变量）也必须带上，否则估计时才发现列没了。
        """
        out: list[tuple[str, str]] = []

        def add(col: str | None, role: str) -> None:
            if col and col not in {c for c, _ in out}:
                out.append((col, role))

        add(self.outcome, "outcome")
        for k in self.key:
            add(k, "key")
        for c in self.controls:
            add(c, "control")
        for f in self.fe:
            add(f, "fe")
        add(self.cluster, "cluster")
        add(self.weight, "weight")
        for h in self.het_specs():
            add(h["var"], "group")
        for m in self.mediators:
            add(m, "mediator")
        for r in self.robust_specs():
            if r["kind"] == "alt":
                add(r.get("var"), "alt_outcome")
            elif r["kind"] in {"iv", "replace_key", "subsample"}:
                add(r.get("var"), "aux")
            elif r["kind"] == "weight":
                add(r.get("var"), "weight")
        spec = self.did_spec
        if spec["enabled"]:
            add(spec["treat"], "aux")
        return out

    # -- 校验 ---------------------------------------------------------------
    def validate(self) -> list[str]:
        problems: list[str] = []
        if self.kind not in {"panel", "did"}:
            problems.append(f"未知的研究设计 {self.kind}")
        if self.kind == "panel":
            if not self.outcome:
                problems.append("需要指定因变量")
            if not self.key:
                problems.append("需要至少一个核心解释变量")
            if self.outcome and self.outcome in self.key:
                problems.append("因变量不能同时作为核心解释变量")
            # 聚类层级**不是必填项**：有没有该聚类、聚类到哪一层取决于估计方法与数据结构。
            # 混合 OLS 用异方差稳健标准误就行；面板固定效应用不用聚类、聚到个体还是年份、
            # 要不要双向聚类，是模型设定的一部分而不是录入门槛。缺省时由 prepare 阶段
            # 按"第一个固定效应"推断（没有固定效应就退回 HC1），推断结果写进面板信息，
            # 并在论文里单独用一节比较不同标准误设定下的结论。
            for m in self.mediators:
                if m in {self.outcome, *self.key}:
                    problems.append(f"中介变量 {m} 不能同时是因变量或核心解释变量")
            spec = self.did_spec
            if spec["enabled"] and not spec["treat"]:
                problems.append("做双重差分需要指定处理组指示列（0/1）")
        return problems

    @property
    def is_panel(self) -> bool:
        return self.kind == "panel"


def sanitise(name: str, used: set[str]) -> str:
    """把任意列名转成公式里能用的标识符，并保证唯一。

    pyfixest 的公式解析器对中文列名并不可靠，而用户的数据动不动就是
    ``收入对数``/``企业规模``。统一换成 ``v3`` 这类安全名字，原始名称放进
    ``panel_info.json`` 的 labels，正文与表格仍用原始名称。
    """
    import re

    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(name)).strip("_")
    text = re.sub(r"_+", "_", text)
    if not text or text[0].isdigit():
        text = "v_" + text
    if text in RESERVED:
        text = text + "_var"
    base, i = text, 2
    while text in used:
        text = f"{base}_{i}"
        i += 1
    used.add(text)
    return text
