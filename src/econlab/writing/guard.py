"""确定性质量门禁：在论文落盘前拦截硬伤与越界表述。

只做代码能可靠判断的事（占位符、数字一致、引用配对、因果词、报菜名、套话），
不判断"学术质量"——那是模型评审与人工的事。每条发现带位置与证据，写到
paper/quality_report.json，供网页速览卡与评测读取。

用法：
    report = guard(main_tex, results_dir, study, plan)
    if not report["ok"]: ...
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .anti_ai import audit as audit_ai_tells, score_from_findings
from .contracts import (
    BANNED_PHRASES,
    CLAIM_STRENGTH,
    GAP_CHAIN_MARKERS,
    SYNTHETIC,
    LockedZone,
    SourcePolicy,
    extract_locked,
    is_causal_assertion,
    max_allowed_strength,
)

SEV_HIGH = "high"
SEV_MED = "medium"
SEV_LOW = "low"


def _finding(check: str, severity: str, message: str, evidence: str = "") -> dict:
    return {"check": check, "severity": severity, "message": message, "evidence": evidence[:200]}


def _strip_tex(text: str) -> str:
    """去掉 LaTeX 命令与注释，留下可被词表匹配的中文正文。

    注意：``\\%`` 是 LaTeX 的百分号转义，不是行注释。必须先保护它再剥离 ``%`` 注释，
    否则会把「63\\% 的总效应归因于…」整句当成注释删掉，漏掉因果越界检查。
    """
    text = text.replace(r"\%", "__PCT__")  # 保护转义百分号
    text = re.sub(r"%.*", "", text)  # 行注释
    text = text.replace("__PCT__", "%")  # 还原
    text = re.sub(r"\\(?:label|ref|eqref|cite|input|includegraphics)[^\n]*", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)  # \command[opt]
    text = text.replace("{", " ").replace("}", " ").replace("$", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def _theory_section_text(tex: str) -> str:
    """切出「理论分析与研究假设」一节的正文（到下一个 \\section 为止）。"""
    m = re.search(r"\\section\{理论分析与研究假设\}(.*?)(?=\\section\{|\\end\{document\})", tex, re.S)
    return m.group(1) if m else ""


def check_placeholders(text: str) -> list[dict]:
    found = []
    for phrase in BANNED_PHRASES["占位符"]:
        # 支持 {unit_label} 这类模板残留的字面片段（花括号在 tex 里可能保留）
        if phrase in text or phrase.replace("{", r"\{").replace("}", r"\}") in text:
            found.append(_finding("placeholder", SEV_HIGH, f"占位符残留：{phrase}", phrase))
    return found


def check_numbers_consistency(text: str, zone: LockedZone) -> list[dict]:
    """正文里的三位小数若不在结果 JSON 的锁定区，视为疑似编造或前后打架。

    派生量（如 21.3% 的百分比、标准化系数）不在锁定区——只核对三位小数形态，
    避免误伤合法派生数字。这延续评测里"LLM 判数字会误伤"的既有结论。
    """
    found = []
    # 用去注释后的正文：模板里的 LaTeX 注释（如 siunitx 的 -0.3874）不是论文数字
    nums = set(re.findall(r"(?<!\d)-?\d+\.\d{3}(?!\d)", _strip_tex(text)))
    known = {float(n) for n in zone.numbers}

    def is_derived(x: float) -> bool:
        """两个已知数的差/和落在容差内 → 合法派生数（极差、组间差、前后差）。

        这延续评测里的既有结论：描述统计与派生量不能当编造处理。
        """
        for a in known:
            for b in known:
                if abs((a - b) - x) < 2e-3 or abs((a + b) - x) < 2e-3:
                    return True
        return False

    unknown = sorted(n for n in nums
                     if n not in zone.numbers and not is_derived(float(n)))
    if unknown:
        found.append(_finding(
            "numbers", SEV_HIGH,
            f"正文有 {len(unknown)} 个三位小数不在结果文件中",
            "、".join(unknown[:12]),
        ))
    return found


def check_citations(text: str, *, require_cite: bool = True) -> list[dict]:
    """正文作者年份引用必须与文末 bibliography 的 \bibitem 对得上。

    治 H3：正文写 (Goodman-Bacon, 2021) 但文末是数字编号、无 cite 命令。
    启发式：抽取正文的 (作者, 年份) 与 bibitem 键，若两者都存在但完全不重叠，报错。
    """
    found = []
    author_year = set(re.findall(r"(?:[A-Z][A-Za-z\-']+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']+)*)[,，]\s*(19|20)\d{2}", text))
    # 上面的正则只捕获年份，改为直接匹配整串
    author_year = set(re.findall(r"[A-Z][A-Za-z\-']+(?:\s+(?:and|&)\s+[A-Z][A-Za-z\-']+)*,\s*(?:19|20)\d{2}", text))
    bib_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    # \cite{a,b,c} 中的逗号分隔多个键，需拆开逐一核对
    cite_keys: set[str] = set()
    for group in re.findall(r"\\cite\{([^}]+)\}", text):
        cite_keys |= {k.strip() for k in group.split(",") if k.strip()}
    if bib_keys and author_year and not cite_keys:
        found.append(_finding(
            "citations", SEV_HIGH,
            f"正文有 {len(author_year)} 处作者年份引用，但全文无 \\cite，文末 {len(bib_keys)} 条文献无法对应",
            "、".join(sorted(author_year)[:5]),
        ))
    if cite_keys:
        dangling = sorted(cite_keys - bib_keys)
        if dangling:
            found.append(_finding("citations", SEV_HIGH, f"\\cite 引用了不存在的文献键：{dangling[:5]}"))
    # 中文占位式/虚构作者年份引用（如「（作者A，年份）」「（某某，20XX年）」）。
    # 这类串是改写层为满足「已有文献做了什么」而凭空注入的硬伤，直接暴露在 PDF 里，
    # 上面的英文作者正则与字面占位符词表都覆盖不到，必须单独拦截。
    fake_cn = re.findall(
        r"[（(][^）)]{0,24}?(?:作者\s*[A-ZＡ-Ｚ]|某某一?|某某某|[A-ZＡ-Ｚ]\s*某)"
        r"[^）)]{0,24}?[，,]?\s*(?:年份|20XX年|\d{4}年)[^）)]*[）)]",
        text,
    )
    # 更宽的一网：即便不在括号里，「作者A，年份 / 作者，20XX年」也应拦截
    fake_cn += re.findall(r"(?:作者\s*[A-ZＡ-Ｚ]|某某一?)[，,、]?\s*(?:年份|20XX年)", text)
    if fake_cn:
        found.append(_finding(
            "citations", SEV_HIGH,
            f"正文有 {len(fake_cn)} 处占位式/虚构的作者年份引用，须改为「既有研究」泛指或删除",
            "、".join(fake_cn[:5]),
        ))
    return found


def check_claim_strength(text: str, plan: dict[str, Any]) -> list[dict]:
    """因果词越界：没做外生识别却把本文结果写成因果断言。

    两处语境豁免：①「要被解释为因果效应，需要…」「把条件相关说成因果效应是过度声明」
    这类讨论识别条件的句子本身在否定因果解释；② 假说命题（假说1：X 促进 Y）与带作者
    年份的文献转述都是合规写法。判定与改写层共用 is_causal_assertion。
    """
    found = []
    allowed = max_allowed_strength(plan)
    rank = {"none": 0, "contextual": 1, "observational": 2, "direct": 3, "causal": 4}
    # 理论章按体裁是因果机制推演（假说本身即"X 通过 M 促进 Y"的因果命题），
    # 用「降低沉没成本/提高技术含量」是规范写法，不是对本文实证结果的断言。
    # 与 claim_evidence 的理论章豁免一致：剔除该节正文，其余章节照常严格检查。
    theory = _theory_section_text(text)
    body = text.replace(theory, " ") if theory else text
    plain = _strip_tex(body)
    if rank[allowed] < rank["causal"]:
        for word, need in CLAIM_STRENGTH.items():
            if need != "causal":
                continue
            if is_causal_assertion(plain, word):
                found.append(_finding(
                    "causal_overreach", SEV_HIGH,
                    f"未做外生识别（当前最高证据：{allowed}），但出现因果断言「{word}」",
                    word,
                ))
    return found


def check_banned(text: str) -> list[dict]:
    found = []
    plain = _strip_tex(text)
    for group in ("套话", "辩护口吻", "工程贡献"):
        for phrase in BANNED_PHRASES[group]:
            if phrase in plain:
                found.append(_finding("style", SEV_MED, f"{group}：{phrase}", phrase))
    return found


def check_gap_chain(text: str) -> list[dict]:
    """文献述评必须有缺口链标记（不足→本文）。缺任意一个记低危提醒。"""
    plain = _strip_tex(text)
    has_gap = any(m in plain for m in GAP_CHAIN_MARKERS[:4])
    has_this = any(m in plain for m in GAP_CHAIN_MARKERS[4:])
    if not (has_gap and has_this):
        return [_finding(
            "gap_chain", SEV_LOW,
            "文献述评缺少「研究缺口→本文切入」的完整逻辑链",
            f"缺口标记={has_gap}, 本文标记={has_this}",
        )]
    return []


def check_demo_banner(text: str, policy: SourcePolicy, *, is_truth_benchmark: bool = False) -> list[dict]:
    """B 定位：合成数据必须在首页显著标注演示数据。

    真值对照分两种：
    - 固定 DID 基准（has_truth=True）本身就是方法学 benchmark，正文写「与真值对照」是其
      核心卖点，允许；只要带演示标注即可。
    - generic 面板演示（synthetic 且 has_truth=False）没有真值来源，正文出现「真值」属越界。
    """
    found = []
    if policy.is_demo:
        if "演示数据" not in text:
            found.append(_finding("demo_banner", SEV_HIGH, "合成数据论文首页缺少「演示数据」标注"))
        if not is_truth_benchmark and "真值" in _strip_tex(text) and not policy.allow_truth_talk:
            found.append(_finding("truth_talk", SEV_HIGH, "B 定位下正文不得出现「与真值对照」类表述", "真值"))
    return found


def guard(
    main_tex: str,
    results_dir: str | Path,
    study: Any,
    plan: dict[str, Any] | None = None,
    *,
    literature_tex: str = "",
) -> dict:
    """运行全部检查，返回可 JSON 序列化的报告。"""
    plan = plan or {}
    policy = SourcePolicy.for_study(study)
    zone = extract_locked(results_dir)

    findings: list[dict] = []
    findings += check_placeholders(main_tex)
    findings += check_numbers_consistency(main_tex, zone)
    findings += check_citations(main_tex)
    findings += check_claim_strength(main_tex, plan)
    findings += check_banned(main_tex)
    # 反 AI 腔审计（移植自 academic-humanizer / econ-writing-skill）：
    # 全部为 medium，不阻塞构建，但必须出现在报告里供改写层复审与用户核查。
    ai_report = audit_ai_tells(main_tex)
    # 理论章按体裁是无数字的定性推演（前景文第三章也是纯机制文字+假说），
    # 「主张必须有数字锚点」的规则对它系统性误伤。按章节结构过滤掉理论章内的
    # claim_evidence，而保留其它章节的同类检查——这样不依赖改写层的句子位置。
    theory_text = re.sub(r"\s+", "", _theory_section_text(main_tex))
    def _in_theory(evidence: str) -> bool:
        if not theory_text or not evidence:
            return False
        # evidence 是句子截断，取前 24 个非空白字符做子串匹配，容忍改写层的空格差异
        probe = re.sub(r"\s+", "", evidence)[:24]
        return len(probe) >= 12 and probe in theory_text
    ai_findings = [
        f for f in ai_report["findings"]
        if not (f["check"] == "claim_evidence" and _in_theory(f["evidence"]))
    ]
    findings += ai_findings
    is_truth_benchmark = bool(getattr(study, "has_truth", False))
    findings += check_demo_banner(main_tex, policy, is_truth_benchmark=is_truth_benchmark)
    if literature_tex:
        findings += check_gap_chain(literature_tex)

    high = sum(1 for f in findings if f["severity"] == SEV_HIGH)
    return {
        "ok": high == 0,
        "source": policy.source,
        "checks": {
            "placeholder": not any(f["check"] == "placeholder" for f in findings),
            "numbers": not any(f["check"] == "numbers" for f in findings),
            "citations": not any(f["check"] == "citations" for f in findings),
            "claim_strength": not any(f["check"] == "causal_overreach" for f in findings),
            "style": not any(f["check"] == "style" for f in findings),
            "demo_banner": not any(f["check"] == "demo_banner" for f in findings),
            "anti_ai": not any(f["check"] == "ai_tell" for f in findings),
            "claim_evidence": not any(f["check"] == "claim_evidence" for f in findings),
        },
        "ai_tell_score": score_from_findings(ai_findings),
        "counts": {"high": high, "medium": sum(1 for f in findings if f["severity"] == SEV_MED),
                   "low": sum(1 for f in findings if f["severity"] == SEV_LOW)},
        "findings": findings,
    }


def write_report(report: dict, paper_dir: str | Path) -> Path:
    path = Path(paper_dir) / "quality_report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
