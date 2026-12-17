"""方式1：用 LLM 把中文研究描述解析成研究设计（语义桥）。

与规则版 :mod:`econlab.brief` 的分工
------------------------------------
规则版靠字面匹配，认不出「全要素生产率 → tfp」「盈利能力 → roa」这类
中文概念与英文缩列的对应。本模块用 LLM 的领域知识搭这座桥：

* 输入：用户的一段中文描述 + 数据列画像（列名/类型/取值/基数/均值）；
* 输出：与 ``Design.from_dict`` 兼容的 dict + 一份识别回执；
* 兜底：无密钥 / 超时 / 解析失败时由调用方退回规则版，绝不让输入链路挂掉。

成本约束（用户余额有限）
------------------------
* 用最省的 deepseek-flash，关闭 thinking；
* 列画像只送必要字段，最多 40 列；max_tokens 限 1600；
* 用 function calling 强约束输出结构，避免多轮重试。

每个被 LLM 认出的列名都会被校验：必须真实存在于数据列里，否则丢弃并记为存疑——
延续规则版"可审计、不编数"的原则。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Any

from .brief import BriefResult, _Cols
from .local_config import load_local_env


@dataclass
class LLMBriefResult:
    design: dict[str, Any]
    receipt: list[dict[str, str]] = field(default_factory=list)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    components: list[str] = field(default_factory=list)
    engine: str = "llm"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 告诉 LLM 的研究设计结构。用 JSON Schema 作为 function 的 parameters，
# 让模型按固定键输出，省掉"从自然语言里刨 JSON"的脆弱正则。
_PARSE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_design",
        "description": "把用户中文研究描述解析为结构化研究设计。只能使用给定列名。",
        "parameters": {
            "type": "object",
            "properties": {
                "outcome": {"type": "string", "description": "被解释变量/因变量的列名；没认出填空字符串"},
                "keys": {"type": "array", "items": {"type": "string"}, "description": "核心解释变量列名，通常1个"},
                "controls": {"type": "array", "items": {"type": "string"}, "description": "控制变量列名"},
                "fe": {"type": "array", "items": {"type": "string"}, "description": "固定效应列名，如企业id列、年份列"},
                "cluster": {"type": "string", "description": "标准误聚类的列名；没认出填空字符串"},
                "mediators": {"type": "array", "items": {"type": "string"}, "description": "中介/机制变量列名"},
                "het": {
                    "type": "array",
                    "description": "异质性分组。mode: binary(0/1)/values(多分类如东中西部)/median(连续按中位数)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "var": {"type": "string", "description": "分组列名"},
                            "mode": {"type": "string", "enum": ["binary", "values", "median", "mean", "cut"]},
                        },
                        "required": ["var", "mode"],
                    },
                },
                "robust": {
                    "type": "array",
                    "description": "稳健性检验。kind 从允许清单里选；需要列的(kind=replace_key/alt/iv)用 var 指明替换列。",
                    "items": {
                        "type": "object",
                        "properties": {
                            "kind": {"type": "string"},
                            "var": {"type": "string"},
                            "order": {"type": "integer"},
                        },
                        "required": ["kind"],
                    },
                },
                "receipt": {
                    "type": "array",
                    "description": "逐条说明：用户原话里的概念、映射到的列、依据",
                    "items": {
                        "type": "object",
                        "properties": {
                            "concept": {"type": "string"},
                            "column": {"type": "string"},
                            "why": {"type": "string"},
                        },
                    },
                },
                "unresolved": {
                    "type": "array",
                    "description": "用户提到但数据里找不到对应列的概念",
                    "items": {"type": "string"},
                },
            },
            "required": ["outcome", "keys", "controls", "fe", "cluster", "mediators",
                         "het", "robust", "receipt"],
        },
    },
}

_SYSTEM = """你是中文实证经济学研究助理。用户用一段中文描述他的数据列要怎么用来做实证分析。
你的任务是把这段描述解析成结构化的研究设计，并把中文概念正确对应到数据里的真实列名。

对应列名的规则（这是关键）：
1. 数据列名多是英文缩写，你要用经济/统计常识把中文概念翻译成列。例如：
   - 全要素生产率/TFP → tfp；产品质量/创新质量 → quality；企业规模 → lnsize；
   - 资本深化/资本密集度 → lncapint；企业年龄 → lnage；盈利能力/资产收益率/ROA → roa；
   - 资产负债率/杠杆 → leverage；产权性质/国企 → soe；年份 → year。
2. 用列画像辅助判断：只有 0/1 的列通常是虚拟变量（soe=产权、public=上市）；
   n_unique 极大的字符串/整数列通常是个体 ID（可作固定效应/聚类）；min-max 是年份的是时间列。
3. 只能使用「可用列名」里出现的列，绝不能编造列名。认不出来就放进 unresolved，并在 receipt 里说明。
4. 一个概念可能对应多列时，按用户描述选最贴切的一列；拿不准时在 receipt 的 note 里写明备选。

分析意图的映射：
- 「基准回归」是默认必做，不用单独标；
- 「按东中西部/产权/规模分组的异质性」→ het，每项写 var(列名) 和 mode：
  取值≥3类用 "values"（如东中西部），0/1 用 "binary"，连续变量用 "median"；
- 「稳健性」按类型填 robust 的 kind：
  替换核心解释变量→replace_key（并填 var）、替换因变量→alt、缩尾→winsor、
  滞后→lag、缩短样本区间→subsample_year、工具变量→iv、平方项→quadratic、
  分位数→quantile、加权→weight、自定义子样本→subsample。
  从话里找出替换用的是哪一列，填进该项的 var。

固定效应与聚类：
- 「企业/个体固定效应」「年份固定效应」→ fe 填对应列名；
- 「聚类到企业/按企业聚类」→ cluster 填对应列名。

输出 receipt 回执：每条写 concept(用户原话概念)、field(填到哪个字段)、
column(最终用的列名)、note(匹配理由或存疑说明)。让用户能核对你怎么理解的。

语气：只输出结构化结果，不要解释性文字。"""


def _client():
    """返回 (base, key, model)；无密钥返回 None。复用写作链同一套配置。"""
    load_local_env()
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.deepseek.com/v1")
    key = os.environ.get("LLM_API_KEY") or os.environ.get("EVAL_LLM_API_KEY") or ""
    model = os.environ.get("EVAL_GEN_MODEL") or os.environ.get("EVAL_LLM_MODEL", "deepseek-flash")
    if not key:
        return None
    return base, key, model


def _column_brief(columns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把列画像压缩成给 LLM 的精简视图（控制 token）。"""
    out = []
    for c in columns or []:
        name = c.get("name")
        if not name:
            continue
        item: dict[str, Any] = {"name": name, "kind": c.get("kind")}
        if c.get("n_unique") is not None:
            item["n_unique"] = c.get("n_unique")
        if c.get("kind") == "bin":
            item["values"] = [0, 1]
        elif c.get("values") is not None:
            vals = c.get("values")
            item["values"] = vals[:8] if isinstance(vals, list) else vals
        if c.get("min") is not None and c.get("max") is not None:
            item["range"] = [round(float(c["min"]), 2), round(float(c["max"]), 2)]
        out.append(item)
    return out[:40]


def parse_brief_llm(text: str, columns: list[dict[str, Any]]) -> LLMBriefResult | None:
    """用 LLM 解析研究描述。失败/无密钥返回 None，由调用方回退规则版。"""
    import urllib.error
    import urllib.request

    cfg = _client()
    if cfg is None:
        return None
    base, key, model = cfg

    colbrief = _column_brief(columns)
    colnames = [c["name"] for c in colbrief]
    user = (
        f"用户描述：\n{text}\n\n"
        f"可用列名：{', '.join(colnames)}\n\n"
        f"列画像：\n{json.dumps(colbrief, ensure_ascii=False)}\n\n"
        "请调用 emit_design 输出研究设计。"
    )
    body: dict[str, Any] = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": 1600,
        "messages": [
            {"role": "system", "content": _SYSTEM},
            {"role": "user", "content": user},
        ],
        "tools": _PARSE_TOOL,
        "tool_choice": {"type": "function", "function": {"name": "emit_design"}},
    }
    if "api.deepseek.com" in base:
        body["thinking"] = {"type": "disabled"}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if not calls:
        return None
    args = json.loads(calls[0]["function"]["arguments"])

    # 用 _Cols 做真实列校验：LLM 认出的列必须存在于数据里，否则丢弃。
    resolver = _Cols(columns, None)
    def valid(name: Any) -> str | None:
        if not isinstance(name, str) or not name.strip():
            return None
        hit, _ = resolver.resolve(name)
        return hit

    receipt: list[dict[str, str]] = []
    for r in args.get("receipt") or []:
        concept = str(r.get("concept") or "")
        col = valid(r.get("column")) if r.get("column") else None
        receipt.append({
            "source": concept,
            "field": "llm",
            "value": col or str(r.get("column") or ""),
            "status": "llm-ok" if col else "llm-unresolved",
            "note": str(r.get("why") or ""),
        })

    outcome = valid(args.get("outcome"))
    keys = [c for c in (valid(x) for x in (args.get("keys") or [])) if c]
    controls = [c for c in (valid(x) for x in (args.get("controls") or [])) if c]
    fe = [c for c in (valid(x) for x in (args.get("fe") or [])) if c]
    cluster = valid(args.get("cluster"))
    mediators = [c for c in (valid(x) for x in (args.get("mediators") or [])) if c]

    het: list[dict[str, Any]] = []
    for h in args.get("het") or []:
        var = valid(h.get("var"))
        if var:
            item = {"var": var, "mode": h.get("mode") or "median"}
            if item["mode"] == "values":
                vals = resolver.values(var)
                if vals:
                    item["values"] = vals
            het.append(item)

    robust: list[dict[str, Any]] = []
    for r in args.get("robust") or []:
        kind = str(r.get("kind") or "")
        if not kind:
            continue
        item: dict[str, Any] = {"kind": kind}
        var = valid(r.get("var"))
        if var:
            item["var"] = var
        if r.get("order"):
            item["order"] = int(r["order"])
        robust.append(item)

    unresolved = [str(x) for x in (args.get("unresolved") or [])]
    design = {
        "kind": "panel",
        "outcome": outcome,
        "key": keys,
        "controls": [c for c in controls if c != outcome and c not in keys],
        "fe": fe,
        "cluster": cluster,
        "mediators": [m for m in mediators if m != outcome and m not in keys],
        "het": het,
        "robust": robust,
        "did": {"enabled": False},
    }
    warnings: list[str] = []
    if not outcome:
        warnings.append("没能从描述里认出被解释变量，请手动指定")
    if not keys:
        warnings.append("没能从描述里认出核心解释变量，请手动指定")
    return LLMBriefResult(
        design=design, receipt=receipt,
        unresolved=unresolved, warnings=warnings,
        components=[], engine="llm",
    )
