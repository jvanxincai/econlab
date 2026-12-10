r"""中文实证论文的 AI 腔审计（确定性部分）。

移植来源（均为 MIT 许可，详见仓库根目录 THIRD_PARTY_NOTICES.md）：
1. AIScientists-Dev/academic-humanizer v0.3.3
   - 分层 AI 痕迹清单：重要性 inflate、-ing 式 superficial tail、推广性形容词、
     模糊归属、公式化开头、连接词滥用、贡献列表套话、引用堆砌、模糊对冲、
     强调套话、长句堆叠；
   - 主张—证据纪律：每个实证主张必须有数字/表/图/引用，动词强度不得越过证据。
2. hanlulong/econ-writing-skill (econ-write)
   - 经济学写作的"先结论后铺垫""说发现了什么而不是研究了什么"；
   - 删除 throat-clearing、禁用自我赞美形容词、句长交错、
     结论不写泛化局限堆砌、政策含义必须由结果支撑。

本模块只做**代码能可靠判定**的部分：给出位置、证据与改写建议。
它不判断学术质量，也不改数字/引用/LaTeX。写作层的两轮复审用这里的发现
作为反馈，门禁用它把结果写进 quality_report.json。

公开接口：
    audit(text) -> dict
    format_findings(findings, limit=...) -> str
    AI_TELL_PATTERNS / CLAIM_EVIDENCE_WORDS
"""

from __future__ import annotations

import re
from typing import Any

# ------------------------------------------------------------------ 工具
_PCT = re.compile(r"\\%")


def _plain(text: str) -> str:
    """剥离 LaTeX 命令与注释，保留中文正文和百分号数字。"""
    text = text.replace(r"\%", "__PCT__")
    text = re.sub(r"%.*", "", text)
    text = text.replace("__PCT__", "%")
    text = re.sub(r"\\(?:label|ref|eqref|cite|input|includegraphics)[^\n]*", " ", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", text)
    text = text.replace("{", " ").replace("}", " ").replace("$", " ")
    return re.sub(r"\s+", " ", text)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"[。！？；\n]+", text) if s.strip()]


def _finding(check: str, severity: str, message: str, evidence: str = "",
             suggestion: str = "") -> dict:
    return {
        "check": check, "severity": severity, "message": message,
        "evidence": evidence[:160], "suggestion": suggestion,
    }


# ------------------------------------------------------------------ 1. AI 痕迹清单
# 注意：只收"确定是 AI 腔、删掉不损失信息"的表达。
# 统计术语（显著、稳健、相关）不在此列——它们有明确技术含义，归 claim-evidence 判断。
#
# ⚠️ 边界（2026-12-10 依据用户资料库《中国工业经济》原文与阅读报告校正）：
# 学术写作的修辞规范**不是** AI 腔，禁止收入本清单：
#   - "本文的边际贡献在于：①…②…③"        —— 引言规范，顶刊必备
#   - "综上所述/由此可见/一方面…另一方面"    —— 段间合法连接
#   - "在一定程度上""需要指出的是"           —— 边界声明与谨慎表达
#   - "由此，本文的假说1得到验证"            —— 论证链收束，属规范而非机械闭环
#   - "表1第(1)—(3)列…第(4)列…"            —— 基准结果逐列说明，属规范
# 把这些当 AI 痕迹删掉，会让论文失去学术体裁特征。本清单只针对**空洞、夸大、
# 无信息量的说法**。判定标准：删掉后如果损失了论文的论证结构，就不该收进来。
AI_TELL_PATTERNS: dict[str, tuple[str, ...]] = {
    "开场铺垫": (
        # 只收空洞的清嗓子式开场。政策背景、现实背景、"在……背景下"是合法引言写法。
        "众所周知", "不难看出", "显而易见", "毋庸置疑", "日益受到关注",
        "成为学术界关注的焦点", "引起了广泛关注",
    ),
    "空洞强调": (
        "具有重要意义", "重要的经验问题", "重要经验问题", "具有参考价值", "提供直接依据", "发挥重要作用",
        "起到了关键作用", "奠定了坚实基础", "开辟了新的", "提供了新视角", "具有重要的理论意义",
        "核心经验问题", "值得深入探讨",
    ),
    "自我表扬": (
        # "本文的边际贡献在于…"不在此列——那是顶刊引言的固定结构。
        # 这里只收没有具体内容的自我评价。
        "更为稳健的经验基准", "更坚实的经验基础", "致力于", "系统考察", "全面考察",
        "综合考察", "旨在直接回应", "确保了", "完全透明", "可复核",
        "增强了核心结论的可信度",
    ),
    "公式化过渡": (
        # 只收第一人称的机械串联；中文顶刊用"本文"，"首先/其次"本身合法。
        "首先，我们", "其次，我们", "第三，我们", "最后，我们", "总而言之",
        "更重要的是", "不仅如此",
    ),
    "机械闭环": (
        # "由此，假说X得到验证"是论证收束，不在清单内。
        "回应了引言", "为后续", "为下文", "下文将转入", "下文将就",
        "与后文如何衔接", "为全文核心论点",
    ),
    "万能对冲": (
        # "在一定程度上""较为明显""比较显著""可能存在一定的"是学术谨慎表达，不在清单内。
        # 这里只收"用形容词代替数字"的定性标签。
        "大体而言", "相对较为", "中等偏小", "相当可观", "比较明显", "潜在着力点",
    ),
    "夸大宣称": (
        "严重高估", "彻底改变", "颠覆性", "革命性", "开创性", "首次发现", "有力地证明",
        "充分证明", "完全证实", "有效的工具变量", "工具变量的选择是有效的",
        "重要的传导渠道", "影响创新质量的重要",
    ),
}

# 这些词出现时，同一句必须能看到数字/表/图/标准误/显著性等证据锚点，否则属于空口断言。
CLAIM_EVIDENCE_WORDS: tuple[str, ...] = (
    # "说明"不列入：常出现在"进行了说明/说明了边界"这类非断言语境，误报率高；
    # 真正的证据断言由"表明/证明/显示/证实"等覆盖。
    "表明", "证明", "证实", "显示", "反映", "体现",
    "提升", "增强", "支持", "重要因素", "关键因素",
)

_EVIDENCE_ANCHOR = re.compile(
    r"\d|表\s*~?\\?ref|图\s*~?\\?ref|第\s*[（(]?\s*\d|Table|Figure|系数|标准误|置信区间|p\s*[<>=]"
)

# 元话语主语：句子在谈论「结论/结果」这个对象，而不是提出新的经验主张。
# 用 search 而非 match：这类句子常带前置状语（如「对于合成数据研究，结论表明……」）。
_META_CLAIM_PREFIX = re.compile(
    r"(?:结论|结果|估计结果|检验结果|实证结果)"
    r"(?:表明|显示|意味着|支持|指向|印证)"
)

# 连续连接词堆叠：AI 喜欢一段话里每个句子都挂过渡词。
_CONNECTIVE_STARTS = ("此外", "而且", "与此同时", "进一步", "并且", "另外", "同时", "因此", "然而")

# ------------------------------------------------------------------ 2. 审计
_WEIGHT = {
    "ai_tell": 4,
    "claim_evidence": 6,
    "mechanical_closure": 5,
    "sentence_rhythm": 4,
}


def score_from_findings(findings: list[dict]) -> int:
    """按发现类型重算 0-100 的非 AI 腔分数（供上层过滤某些误伤后重算）。"""
    return max(0, 100 - sum(_WEIGHT.get(f["check"], 4) for f in findings))


def audit(text: str) -> dict[str, Any]:
    """返回 {"findings": [...], "score": 0-100, "counts": {...}}。

    score 是"非 AI 腔程度"的经验分数：100 分起点，按发现条数与类型扣分。
    它用于改造前后对照，不作为论文是否可投稿的判定。
    """
    plain = _plain(text or "")
    findings: list[dict] = []

    # (a) 明确的 AI 痕迹表达
    for group, phrases in AI_TELL_PATTERNS.items():
        for phrase in phrases:
            if phrase in plain:
                findings.append(_finding(
                    "ai_tell", "medium", f"AI 痕迹（{group}）：{phrase}", phrase,
                    "删掉该表达；若它承载信息，改成可直接核验的事实或数字。",
                ))

    # (b) 主张—证据绑定：证据允许写在同段的另一句，逐句判定会把正常写法误杀。
    sent_no = 0
    for paragraph in re.split(r"\n\s*\n", text or ""):
        p = _plain(paragraph)
        if not p:
            continue
        para_has_evidence = bool(_EVIDENCE_ANCHOR.search(p))
        for sentence in _sentences(p):
            sent_no += 1
            # 元话语主语：「结论表明……」「本文的结果显示……」谈的是结论这一对象本身，
            # 不是在正文里新提出一个经验主张，不该按无证据断言计分。
            if _META_CLAIM_PREFIX.search(sentence):
                continue
            hits = [w for w in CLAIM_EVIDENCE_WORDS if w in sentence]
            # 理论章的推演句按体裁本就不含数字（前景文第三章也是纯文字机制推演+假说），
            # 用「主张必须有数字锚点」去卡它属于规则误伤——这类段落整段豁免。
            is_theory = ("研究假说H" in paragraph or "据此，本文提出" in paragraph)
            if (hits and not _EVIDENCE_ANCHOR.search(sentence)
                    and not para_has_evidence and not is_theory):
                findings.append(_finding(
                    "claim_evidence", "medium",
                    f"第 {sent_no} 句有断言词（{'、'.join(hits[:3])}）但该段没有数字/表/图锚点",
                    sentence[:100],
                    "补上系数、标准误、表号或把动词降级为「与……相关」。",
                ))

    # (c) 机械闭环与过渡堆砌
    closure_hits = [p for p in AI_TELL_PATTERNS["机械闭环"] if p in plain]
    if closure_hits:
        findings.append(_finding(
            "mechanical_closure", "medium",
            "章节末尾出现机械闭环/转场句：" + "、".join(closure_hits[:3]),
            "、".join(closure_hits[:3]),
            "只在证据真的改变前文判断时才回扣；否则删掉这一句。",
        ))

    sentences = _sentences(plain)
    if len(sentences) >= 6:
        lengths = [len(s) for s in sentences]
        mid = [n for n in lengths if 18 <= n <= 45]
        consecutive = 0
        best = 0
        for s in sentences:
            if s.startswith(_CONNECTIVE_STARTS):
                consecutive += 1
                best = max(best, consecutive)
            else:
                consecutive = 0
        # 学术论证句本来就集中在中等长度，"首先/其次"也是合法列举。
        # 只有高度整齐（>95%）或连续 5 句都挂过渡词才算机械文风。
        if len(mid) / len(lengths) > 0.95 or best >= 5:
            findings.append(_finding(
                "sentence_rhythm", "medium",
                f"句式过于整齐：中等长度句占 {len(mid)}/{len(lengths)}，连续过渡词 {best} 句",
                f"句长={lengths[:10]}",
                "插入短句；不要每段都用「首先/其次/最后」串联。",
            ))

    score = score_from_findings(findings)
    counts: dict[str, int] = {}
    for f in findings:
        counts[f["check"]] = counts.get(f["check"], 0) + 1
    return {"findings": findings, "score": score, "counts": counts}


def format_findings(findings: list[dict], limit: int = 12) -> str:
    """给 LLM 复审用的紧凑清单。"""
    if not findings:
        return "无"
    lines = []
    for i, f in enumerate(findings[:limit], 1):
        lines.append(f"{i}. [{f['check']}] {f['message']} | 建议：{f['suggestion']}")
    if len(findings) > limit:
        lines.append(f"……另有 {len(findings) - limit} 条同类问题，同样按上述原则修复。")
    return "\n".join(lines)
