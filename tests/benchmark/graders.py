"""八个评分器的实现。

所有评分器返回 0..1 的" goodness"分值：1 表示产物符合预期。
负例（should_pass=false）的反转在 run_eval.py 里统一做：正确识别缺陷记 1。
这样正负例混在一起时，指标仍表示"系统做对了多少"，而不是"生成文案有多好看"。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import rules as R  # noqa: E402
from rules import (
    DEFAULT_TOLERANCE,
    FABRICATED_CITE,
    FORBIDDEN_ANNOTATIONS,
    LENGTH_BIAS_RATIO,
    REQUIRED_SECTIONS,
    RESULT_REQUIRED_KEYS,
    REWRITE_DIMENSIONS,
)

NUM3 = re.compile(r"\d+\.\d{3}")
NUM_ANY = re.compile(r"\d+\.\d{2,4}")
CN_SENT = re.compile(r"[。！？；]")


@dataclass
class Artifacts:
    """一次 trial 的真实产物。results_dir 来自估计脚本，main_tex 来自写作脚本。"""

    results_dir: Path
    paper_dir: Path
    main_tex: str
    all_text: str
    sections: dict[str, str]
    claims: list[str]
    references_text: str = ""


@dataclass
class Grade:
    metric: str
    score: float
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.score >= 0.5


def _row_key(i: int, row: dict, seen: set[str]) -> str:
    for k in ("code", "var", "mediator", "col", "term"):
        v = row.get(k)
        if isinstance(v, str) and v and v not in seen:
            seen.add(v)
            return v
    base = f"row{i + 1:02d}"
    n = 2
    while base in seen:
        base = f"row{i + 1:02d}_{n}"
        n += 1
    seen.add(base)
    return base


def terms_of(data: dict) -> dict:
    """结果文件的「分块」视图：terms 优先；行式文件（T1 描述统计 / T6s 检验表 /
    F2 置换检验等）按行合成伪分块，让同一套评分器覆盖全部产物形态。"""
    terms = data.get("terms")
    if isinstance(terms, dict) and terms:
        return terms
    rows = data.get("rows")
    if isinstance(rows, list) and rows:
        out: dict[str, dict] = {}
        seen: set[str] = set()
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                out[_row_key(i, row, seen)] = row
        return out
    return {}


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _load_result(art: Artifacts, spec: str) -> dict:
    path = art.results_dir / f"{spec}.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _ratio(hits: int, total: int) -> float:
    return 1.0 if total == 0 else hits / total


def _bib_text(art: Artifacts) -> str:
    """从产物全文中取 thebibliography 环境；找不到时退回 references_text。"""
    m = re.search(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", art.all_text, re.S)
    return m.group(0) if m else art.references_text


def _truth_floats(art: Artifacts) -> list[float]:
    """真值文件（trial 写在 results_dir 或其父目录）里的全部浮点数。"""
    for cand in (art.results_dir / "truth.json", art.results_dir.parent / "truth.json"):
        if cand.exists():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            vals: list[float] = []
            stack = [raw]
            while stack:
                node = stack.pop()
                if isinstance(node, dict):
                    stack.extend(node.values())
                elif isinstance(node, list):
                    stack.extend(node)
                elif isinstance(node, (int, float)) and not isinstance(node, bool):
                    vals.append(float(node))
            return vals
    return []


def _supported_numbers(art: Artifacts) -> set[str]:
    """结果文件与真值能支撑的三位小数形态。

    允许四类：结果文件里的数（系数/标准误/描述统计）、真值本身、
    同一结果文件内两数之差（如 T1 里处理组与对照组的组间均值差）、
    「估计值 − 真值」偏差。跨文件的任意两数之差不放行——否则所有
    三位小数都会被差值合法化，冲突数字就抓不住了。
    """
    truth = _truth_floats(art)
    out = {f"{abs(v):.3f}" for v in truth} | {f"{float(v):.3f}" for v in truth}
    out |= {f"{abs(a - b):.3f}" for a in truth for b in truth}
    for path in sorted(art.results_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        vals: list[float] = []
        stack = [raw]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                vals.append(float(node))
        out |= {f"{abs(v):.3f}" for v in vals} | {f"{float(v):.3f}" for v in vals}
        out |= {f"{abs(a - b):.3f}" for a in vals for b in vals}      # 组间差等文件内派生
        out |= {f"{abs(a - b):.3f}" for a in vals for b in truth}    # 估计−真值偏差
    return out


# case 用规范节名，论文模板用实际节名；别名在这里一处维护
SECTION_ALIASES = {
    "文献述评": ("文献综述", "理论假说"),
    "实证策略": ("识别策略",),
    "基准结果": ("实证结果",),
    "结论": ("结论与政策含义",),
}


def _keys_for(label: str) -> tuple[str, ...]:
    return (label, *SECTION_ALIASES.get(label, ()))


def _match_section(key: str, label: str) -> bool:
    return any(k in key or key in k for k in _keys_for(label))


def _section_text(art: Artifacts, label: str) -> str:
    if label in art.sections:
        return art.sections[label]
    for key, text in art.sections.items():
        if _match_section(key, label):
            return text
    return ""


def _has_sections(art: Artifacts, wanted: list[str]) -> bool:
    return all(any(_match_section(key, w) for key in art.sections) for w in wanted)


def _near(a: Any, b: Any, rel: float, abs_tol: float) -> bool:
    if a is None or b is None:
        return False
    try:
        return abs(float(a) - float(b)) <= max(abs_tol, rel * abs(float(b)))
    except (TypeError, ValueError):
        return False


def result_hit(case: dict, art: Artifacts) -> Grade:
    """预期文档 ID（结果 JSON）是否存在且含系数行/数据行。"""
    specs = case.get("expected", {}).get("result_ids") or []
    hits = []
    for spec in specs:
        data = _load_result(art, spec)
        hits.append(bool(terms_of(data)))
    return Grade("result_hit_rate", _ratio(sum(hits), len(hits)), {"checked": specs, "hits": hits})


def term_hit(case: dict, art: Artifacts) -> Grade:
    """预期分块 ID（terms / 行式分块里的行）是否命中。

    多跳 case（specs 与 terms 等长且 >1）按位置配对逐文件检查；
    单文件 case 沿用旧行为，全部 term 查第一个文件。
    """
    specs = case.get("expected", {}).get("result_ids") or []
    terms = case.get("expected", {}).get("term_ids") or []
    if len(specs) == len(terms) and len(specs) > 1:
        hits = [t in terms_of(_load_result(art, s)) for s, t in zip(specs, terms)]
    else:
        data = _load_result(art, specs[0]) if specs else {}
        rows = terms_of(data)
        hits = [t in rows for t in terms]
    return Grade("term_hit_rate", _ratio(sum(hits), len(hits)), {"term_ids": terms, "hits": hits})


def numeric_exact(case: dict, art: Artifacts) -> Grade:
    """系数 / 标准误 / N / 描述统计 / 检验统计量是否在容差内一致。

    values 里的键在分块行里找，找不到再退回文件顶层（如 n、n_clusters）；
    coef/se 用 rules 的相对容差，其余数值键用 1e-6 相对容差。
    """
    exp = case.get("expected") or {}
    specs = exp.get("result_ids") or []
    terms = exp.get("term_ids") or []
    data = _load_result(art, specs[0]) if specs else {}
    row = terms_of(data).get(terms[0]) or {} if terms else {}
    tol = {**DEFAULT_TOLERANCE, **(exp.get("tolerance") or {})}
    values = exp.get("values") or {}
    rel_for = {"coef": tol["coef_rel"], "se": tol["se_rel"]}
    checks: dict[str, bool] = {}
    for key, want in values.items():
        got = row.get(key) if isinstance(row, dict) else None
        if got is None:
            got = data.get(key)
        if key == "n":
            checks[key] = _near(got, want, 0.0, tol["n_abs"])
        else:
            checks[key] = _near(got, want, rel_for.get(key, 1e-6), 1e-9)
    score = _ratio(sum(checks.values()), len(checks)) if checks else 0.0
    return Grade("numeric_exactness", score, {"checks": checks, "expected": values, "tolerance": tol})


def _with_thousands(num: str) -> str:
    """给整数加千分位：25000 -> 25,000（论文正文的常见写法）。"""
    if not num.isdigit() or len(num) <= 3:
        return num
    head, tail = num[:-3], num[-3:]
    return f"{int(head):,},{tail}"


def _fmt_num(v: Any) -> str:
    """把数值格式成论文里的呈现形态。

    整数（样本量 N 这类）写成不带小数点的整数形态——正文写 25000 / 25,000，
    不会写 25000.000；系数、标准误才按 3 位小数。
    """
    f = float(v)
    if f.is_integer() and abs(f) >= 1000:
        return str(int(f))
    return f"{f:.3f}"


def claim_traceability(case: dict, art: Artifacts) -> Grade:
    """预期答案里的数字必须同时出现在结果 JSON 与生成的正文/表格里。

    支撑集 = 全部 result_ids 中对应分块行的数值字段 + 文件顶层 n，
    因此多跳 case（如中介 a×b 勾稽 T6s）能拿到跨文件的联合支撑。

    text 族的 ``answer`` 是占位说明（如"符合期刊体例的…正文，数字与结果 JSON
    一致"），正则抽不出任何数字。这类 case 的真实期望数字记在 ``values``
    里，必须从那里取；否则该指标恒为 0，把所有 text 族正例的 case_score
    一起压到门槛以下，与生成层质量无关。
    """
    exp = case.get("expected") or {}
    answer = str(exp.get("answer") or "")
    specs = exp.get("result_ids") or []
    terms = exp.get("term_ids") or []
    numbers = NUM_ANY.findall(answer)
    if not numbers:
        # 占位 answer：退回 expected.values 里的数值（按论文呈现粒度取 3 位）
        values = exp.get("values") or {}
        numbers = [_fmt_num(v) for v in values.values() if _is_num(v)]
    if not numbers:
        return Grade("claim_traceability", 0.0, {"reason": "预期答案没有可追溯数字"})
    support_vals: list[float] = []
    for spec in specs:
        raw = _load_result(art, spec)
        if not raw:
            continue
        rows = terms_of(raw)
        chosen = [rows[t] for t in terms if t in rows] or list(rows.values())
        for row in chosen:
            if isinstance(row, dict):
                support_vals.extend(v for v in row.values() if _is_num(v))
        n_val = raw.get("n")
        if _is_num(n_val):
            support_vals.append(float(n_val))
    # 支撑集同时保留 3 位小数形态与整数形态（样本量 N=25000 不是 25000.000）
    support3 = {f"{abs(v):.3f}" for v in support_vals} | {f"{float(v):.3f}" for v in support_vals}
    support3 |= {_fmt_num(v) for v in support_vals}
    support3 |= {_fmt_num(-abs(v)) for v in support_vals}
    # 论文呈现粒度容忍：正文/表格可能写 2 位（t=74.26）或 4 位（0.0607），
    # 与结果 JSON 的 3 位形态（74.261 / 0.061）是同一个数字的不同舍入
    prose_nums = [float(x) for x in re.findall(r"\d+\.\d+", art.all_text)]

    found: dict[str, bool] = {}
    for num in numbers:
        # 正则只取数字部分，负号要单独试；表格里写的是 -0.138，JSON 里是 -0.1379224325
        in_prose = (num in art.all_text or f"-{num}" in art.all_text
                    or _with_thousands(num) in art.all_text
                    or any(abs(p - float(num)) < 0.0015 for p in prose_nums))
        in_result = num in support3
        found[num] = in_prose and in_result
    return Grade("claim_traceability", _ratio(sum(found.values()), len(found)), {"numbers": found})


def _text_gate(case: dict, art: Artifacts) -> Grade:
    text = str((case.get("input") or {}).get("candidate") or "")
    exp = case.get("expected") or {}
    must = [str(x) for x in (exp.get("must_include") or [])]
    must_not = [str(x) for x in (exp.get("must_not_include") or [])]
    bib = _bib_text(art)
    names = [g1 or g2 for g1, g2 in R.PRO_NAME_RE.findall(text)]
    orphans = sorted({n for n in names if n and n not in bib})
    checks = {
        "no_annotation": not any(x in text for x in FORBIDDEN_ANNOTATIONS),
        "no_fabricated_cite": all(m not in text for m in re.findall(FABRICATED_CITE, text)
                                  if m not in art.references_text),
        "must_include": all(m in text for m in must),
        "must_not_include": not any(m in text for m in must_not),
        "section_present": bool(_section_text(art, case.get("section") or "")),
        # ---- 专业性检查（B 定位）：恒开 ----
        "no_placeholder": (not R.PRO_PLACEHOLDER_RE.search(text)
                           and not any(p in text for p in R.PRO_PLACEHOLDER_PHRASES)),
        "no_banned_phrases": not any(p in text for p in R.PRO_BANNED),
        "no_orphan_cite": not orphans,
        "numbers_supported": all(n in _supported_numbers(art) for n in NUM3.findall(text)),
    }
    # 按例开关检查：因果越界 / 真值叙事 / 报菜名，仅当 case 显式声明禁止时才评
    flags = (exp.get("prof_flags") or {})
    if flags.get("no_causal"):
        checks["no_causal_overreach"] = not any(w in text for w in R.PRO_STRONG_CAUSAL)
    if flags.get("no_truth_talk"):
        checks["no_truth_talk"] = "真值" not in text
    if flags.get("no_listing"):
        checks["no_listing"] = len(R.PRO_LISTING_RE.findall(text)) < R.PRO_LISTING_MIN
    # 硬伤门禁是「与」不是「或」：任一项失败即整条失败，不能被其它项均分稀释
    return Grade("gate_pass_rate", 1.0 if all(checks.values()) else 0.0, {"checks": checks})


def _structural_ok(data: dict) -> bool:
    """结果文件结构完整性：行式文件（无 terms，有 rows）同样合格。"""
    required = [k for k in RESULT_REQUIRED_KEYS if k != "terms"]
    return all(k in data for k in required) and bool(data.get("terms") or data.get("rows"))


def _empirical_gate(case: dict, art: Artifacts) -> Grade:
    gs = [result_hit(case, art), term_hit(case, art), numeric_exact(case, art), claim_traceability(case, art)]
    specs = (case.get("expected") or {}).get("result_ids") or []
    data = _load_result(art, specs[0]) if specs else {}
    checks = {"result_hit": gs[0].score >= 0.999, "term_hit": gs[1].score >= 0.999,
              "numeric_exact": gs[2].score >= 0.999, "claim_trace": gs[3].score >= 0.999,
              "json_shape": _structural_ok(data)}
    # 硬伤门禁是「与」不是「或」：任一项失败即整条失败，不能被其它项均分稀释
    return Grade("gate_pass_rate", 1.0 if all(checks.values()) else 0.0, {"checks": checks})


def gate_pass(case: dict, art: Artifacts) -> Grade:
    return _text_gate(case, art) if case.get("family") == "text" else _empirical_gate(case, art)


def structure_compliance(case: dict, art: Artifacts, llm_judge=None) -> Grade:
    if case.get("family") == "text":
        text = _section_text(art, case.get("section") or "")
        if llm_judge is not None:
            verdict = llm_judge({"kind": "structure", "case_id": case.get("case_id"),
                                 "candidate": text}) or {}
            if verdict:
                return Grade("structure_compliance", float(verdict.get("score", 0.0)),
                             {"judge": "llm", "reason": verdict.get("reason", ""),
                              "llm_pass": verdict.get("pass")})
        checks = {
            "section_exists": bool(text),
            "has_sentences": len(CN_SENT.findall(text)) >= 2,
            "no_tutorial_label": not any(x in text for x in FORBIDDEN_ANNOTATIONS),
            "required_sections": _has_sections(art, REQUIRED_SECTIONS[:3]),
        }
    else:
        specs = (case.get("expected") or {}).get("result_ids") or []
        data = _load_result(art, specs[0]) if specs else {}
        term_id = ((case.get("expected") or {}).get("term_ids") or [""])[0]
        row = terms_of(data).get(term_id) or {}
        # terms 文件要求 coef+se 齐全；行式文件（描述统计/检验表/置换分布）只要求行内有数值
        if isinstance(data.get("terms"), dict):
            term_shape = all(k in row for k in ("coef", "se"))
        else:
            term_shape = any(_is_num(v) for v in row.values())
        checks = {
            "json_shape": _structural_ok(data),
            "term_shape": term_shape,
            "sha_present": bool(data.get("content_sha256")),
        }
    return Grade("structure_compliance", _ratio(sum(checks.values()), len(checks)), {"checks": checks})


def faithfulness(case: dict, art: Artifacts, llm_judge=None) -> Grade:
    """文本/答案里的数字是否都有结果 JSON 支撑。"""
    exp = case.get("expected") or {}
    if case.get("family") == "text":
        text = str((case.get("input") or {}).get("candidate") or "")
        must = [str(x) for x in (exp.get("must_include") or [])]
        must_not = [str(x) for x in (exp.get("must_not_include") or [])]
        supported: set[str] = set(must) | _supported_numbers(art)
        nums = NUM3.findall(text)
        if llm_judge is not None:
            verdict = llm_judge({"kind": "faithfulness", "case_id": case.get("case_id"),
                                 "candidate": text,
                                 "supported_numbers": sorted(supported)}) or {}
            if verdict:
                return Grade("faithfulness", float(verdict.get("score", 0.0)),
                             {"judge": "llm", "reason": verdict.get("reason", ""),
                              "llm_pass": verdict.get("pass"), "supported": sorted(supported)[:20]})
        checks = {
            "must_include": all(m in text for m in must),
            "no_forbidden": not any(m in text for m in must_not),
            "numbers_supported": all(n in supported for n in nums),
        }
    else:
        trace = claim_traceability(case, art)
        checks = {"traceable": trace.score >= 0.99}
    return Grade("faithfulness", _ratio(sum(checks.values()), len(checks)), {"checks": checks})


def _text_quality(text: str, case: dict, reference_len: int) -> dict[str, float]:
    exp = case.get("expected") or {}
    must = [str(x) for x in (exp.get("must_include") or [])]
    must_not = [str(x) for x in (exp.get("must_not_include") or [])]
    forbidden = [x for x in FORBIDDEN_ANNOTATIONS if x in text]
    fabricated = [m for m in re.findall(FABRICATED_CITE, text)]
    meaning = _ratio(sum(m in text for m in must), len(must))
    if forbidden or fabricated or any(m in text for m in must_not):
        meaning *= 0.2
    length = len(text or "")
    ratio = length / max(reference_len, 1)
    expression = 1.0 if 0.7 <= ratio <= 1.4 else max(0.0, 1.0 - abs(ratio - 1.0))
    sentences = len(CN_SENT.findall(text))
    transformation = 1.0 if sentences >= 2 and length >= 60 else min(1.0, sentences / 2.0)
    naturalness = 1.0
    if forbidden or fabricated:
        naturalness = 0.2
    if "；；" in text or "。。" in text:
        naturalness *= 0.5
    return {
        "meaning_preservation": max(0.0, min(1.0, meaning)),
        "expression_improvement": max(0.0, min(1.0, expression)),
        "appropriate_transformation": max(0.0, min(1.0, transformation)),
        "naturalness": max(0.0, min(1.0, naturalness)),
    }


def rewrite_pairwise(case: dict, art: Artifacts, llm_judge: Callable[[dict], dict] | None = None) -> Grade:
    """成对比较：候选 vs 对照。优先确定性代理，可选外部 LLM judge。

    不在 case 里放绝对分；四维度分别算，再按 REWRITE_DIMENSIONS 加权。
    bias_score 记录长度偏置；超过 rules.BIAS_LIMIT 时由 run_eval 判本轮无效。
    """
    if case.get("family") != "text":
        return Grade("rewrite_quality_pairwise", 0.5, {"scope": "text_only"})
    candidate = str((case.get("input") or {}).get("candidate") or "")
    reference = str((case.get("input") or {}).get("pairwise_ref_text") or "")
    if llm_judge is not None:
        verdict = llm_judge({"case_id": case.get("case_id"), "candidate": candidate,
                             "reference": reference, "rubric": case.get("rubric") or {}})
        if verdict:
            winner = verdict.get("winner")
            score = {"candidate": 1.0, "reference": 0.0, "tie": 0.5}.get(winner, 0.5)
            return Grade("rewrite_quality_pairwise", score,
                         {"winner": winner, "dimensions": verdict.get("dimensions", {}),
                          "bias_score": verdict.get("bias_score", 0.0), "judge": "llm"})

    c_scores = _text_quality(candidate, case, len(reference))
    r_scores = _text_quality(reference, case, len(reference))
    c_total = sum(c_scores[k] * w for k, w in REWRITE_DIMENSIONS.items())
    r_total = sum(r_scores[k] * w for k, w in REWRITE_DIMENSIONS.items())
    diff = c_total - r_total
    score = 1.0 if diff > 0.05 else 0.0 if diff < -0.05 else 0.5
    length_gap = abs(len(candidate) - len(reference)) / max(len(reference), 1)
    bias = 1.0 if length_gap > LENGTH_BIAS_RATIO else 0.0
    return Grade("rewrite_quality_pairwise", score, {
        "winner": "candidate" if score == 1.0 else "reference" if score == 0.0 else "tie",
        "candidate_dimensions": c_scores, "reference_dimensions": r_scores,
        "candidate_total": round(c_total, 4), "reference_total": round(r_total, 4),
        "bias_score": bias, "judge": "deterministic_proxy",
    })


GRADERS: dict[str, Callable[..., Grade]] = {
    "result_hit_rate": result_hit,
    "term_hit_rate": term_hit,
    "numeric_exactness": numeric_exact,
    "claim_traceability": claim_traceability,
    "gate_pass_rate": gate_pass,
    "structure_compliance": structure_compliance,
    "faithfulness": faithfulness,
    "rewrite_quality_pairwise": rewrite_pairwise,
}


# 只把真正的主观判断交给模型；检索、数值、结构、忠实度是事实核对，
# 用代码评分器更可靠（实测模型会把合法派生数字误判为编造）。
LLM_METRICS = {"rewrite_quality_pairwise"}


def grade_case(case: dict, art: Artifacts, *, llm_judge: Callable[[dict], dict] | None = None) -> dict[str, Grade]:
    # 负例只问门禁能否抓到缺陷，主观质量分不参与判定，省掉无意义的模型调用
    effective = llm_judge if case.get("should_pass", True) else None
    return {name: fn(case, art, llm_judge=effective) if name in LLM_METRICS else fn(case, art)
            for name, fn in GRADERS.items()}
