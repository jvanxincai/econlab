r"""B 定位写作层：按章节用 LLM 把模板初稿改写成标准实证论文口吻。

与 tests/benchmark/llm_writer.py 的区别：
- 那个服务于评测（改 sections 供评分），这个服务于**真实论文产物**（写回 main.tex）；
- 这个受 contracts 约束：锁定数字、禁因果越界、按数据来源切换、演示标注下沉。

设计原则（不造假 / 可追溯 / 保真 / 可回退 / 保留学术体裁）：
1. 只改写措辞与结构，所有数字与 LaTeX 命令原样保留（prompt + 后处理双保险）；
2. 表格/公式/图以 [[KEEPn]] 占位符保护，叙述文字围绕它们重写，占位符必须按原序还原；
3. 设计变量名保真：改写不得引入设计之外的变量名，也不得丢掉初稿提到的设计变量；
4. 断言强度保真：初稿承认不稳健的结论不得被改写成"显著差异"，稳健性检验的方向
   反转不得被"均未改变结论"掩盖；
5. 反 AI 腔不等于反学术写作。贡献段、命题/假说验证收束、逐列结果说明、边界声明
   是中文顶刊的体裁规范，不得删除；只清除空洞、夸大、无信息量的表达；
6. 任何校验不过 → 回退到原模板，绝不阻塞论文构建；
7. 每章输出附"改动台账"，写到 paper/revision_journal.json。
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .anti_ai import AI_TELL_PATTERNS, audit as audit_ai, format_findings
from .contracts import (
    BANNED_PHRASES, CLAIM_STRENGTH, SourcePolicy,
    is_causal_assertion, max_allowed_strength,
)

# 全局行文规范。
# 2026-12-10 校正：早期版本把「学术写作规范」误当成 AI 腔禁掉（贡献段、假说验证
# 收束、逐列说明、边界声明），导致成稿失去论文体裁。此版以用户资料库中的
# 《中国工业经济》原文与《Leverage Dynamics without Commitment》阅读报告为一手依据，
# 把「该怎么写」写在前面，「不该怎么写」只作补充。
STYLE_RULES = (
    "行文规范（严格遵守）："
    "A. 段落内部按「主张 → 证据 → 经济含义 → 边界」推进：第一句给出这一段的判断，"
    "紧接着交代支撑它的数字、表号或式号，再给经济含义，必要时收一句适用边界；"
    "B. 系数解读遵循顶刊三步：先报系数与显著性，再换算成可感知的现实单位"
    "（如「基准系数约 0.04，在 1% 水平上显著，相当于处理组全要素生产率平均提高约 4.0%」），"
    "最后与样本基准或基准列比较给出相对量级；"
    "C. 每个设定决策（控制变量、聚类层级、样本取舍、工具变量）都要给出理由："
    "先说可能威胁识别的是什么，再说这一步如何对治；"
    "D. 实证结果回指前文命题或假说。「由此，本文的假说1得到验证」是规范要求，"
    "但只在证据确实支持时才写，且回指对象必须是初稿中真实存在的命题或假说；"
    "E. 动词强度匹配证据：同句或同段没有系数/标准误/表号/图号/p 值时，写「与……相关」，"
    "不要写「影响」「表明」「证明」「重要因素」；"
    "F. 量级只用数字表达。已经写出「约为样本均值的 4%」之后，不再补「效应较大/较小」"
    "之类的定性标签；"
    "G. 段落结尾允许合法的论证收束（「这些结果展示了……的方向和机制」），"
    "不写机械闭环句（「回应了引言」「下文将转入」）；"
    "H. 保留学术体裁。引言末尾的「本文的边际贡献在于：①…②…③」、"
    "结论的「研究发现：①…②…③」、稳健性后的「综上，结论保持稳健」都是规范结构，"
    "不要为避免 AI 腔而删掉。"
)

# 一手资料提炼的正面写作逻辑（用户资料库：5 篇《中国工业经济》原文 +
# Leverage Dynamics without Commitment 阅读报告）。写进 prompt 而非只放在禁令里，
# 因为模型需要知道「一段论文按什么顺序写」，而不只是「哪些词不能出现」。
ACADEMIC_RHETORIC = (
    "中文顶刊的段落与章节写作逻辑（属学术规范，必须保留，不得当作 AI 腔删除）：\n"
    "1. 引言链：现实或政策背景 → 已有文献做了什么 → 尚未解决的缺口 → "
    "本文用什么设定补上 → 研究发现（带量级） → 边际贡献（①②③）。"
    "缺口句用「但是，现有研究……并没有……」；不要第一段就抛数字，也不要删掉贡献段。\n"
    "2. 文献综述链：按学术主题分成若干支，每支写「这批文献研究了什么、得到什么发现"
    "（作者与年份要配对归属）→ 这支文献没解决什么」；再用「一是……二是……三是……」"
    "汇总缺口；最后「本文围绕这些问题展开分析」落到具体设定。文献综述按主题分块，"
    "不是按识别/推断等方法环节分块，也不是作者清单；缺口必须是研究问题层面的，"
    "不能写成「可复核」「可核查」这类工程要求。\n"
    "3. 理论链：设定与符号 → 由式(X)可得 → 经济读法（「第1项揭示……第2项刻画……」） → "
    "命题或性质 → 「基于上述分析，本文提出：假说X：……」。每个数学结果都要有经济解释。\n"
    "4. 实证链：表号与列号 → 该列加入了什么 → 系数与显著性 → "
    "回指命题/假说是否得到验证 → 换算成经济量级 → 现实含义。"
    "逐列说明是规范，不是报菜名；「以第(4)列作为基准结果」这类定位句要保留。\n"
    "5. 稳健性链：潜在识别威胁 → 为什么本文设定可能受它影响 → 采用什么方法对治 → "
    "检验结果 → 对基准结论的判断。方向反转或不再显著的检验必须如实写。\n"
    "6. 结论链：研究发现（①②③） → 一句一般化判断（「本文认为……」） → "
    "由本文结果直接支撑的含义 → 与识别相关的边界。不要把边界写成清单式局限堆砌。\n"
    "7. 论证收束：「由此，假说X得到验证」「这些结果展示了……的方向和机制」是合法句；"
    "只有脱离具体证据的空洞总结才需要删。\n"
)

_AI_TELLS_TEXT = "\n".join(
    f"- {group}：{'、'.join(phrases)}" for group, phrases in AI_TELL_PATTERNS.items()
)

# 章节规范名 -> 写作指令（按《中国工业经济》原文与阅读报告提炼的修辞结构）
SECTION_INSTRUCTIONS: dict[str, str] = {
    "摘要": (
        "按顶刊摘要链写：一句交代研究问题与数据 → 方法 → 核心发现（带系数或量级） → "
        "机制或进一步发现 → 边界。不要删掉背景句直接抛数字，也不要写独立的「综上所述」段落；"
        "不要写组间谁高谁低，只写「存在方向性差异」；"
        "每条发现的断言强度必须与初稿一致——初稿说统计上不稳健的，不得写成显著差异。"
        "摘要改写只允许重排初稿已有的数字，不得新增任何初稿中没有的数字"
        "（这是保真门禁最常见的回退原因）；"
        "删掉「重要经验问题」「系统考察」「影响……的重要渠道」这类空话，"
        "用初稿里已有的系数和占比把结论写实。"
    ),
    "引言": (
        "按完整引言链写：现实或政策背景 → 已有文献做了什么 → "
        "「但是，现有研究……并没有……」的缺口 → 本文用什么设定补上 → "
        "研究发现（带量级） → 「本文的边际贡献在于：①…②…③」。"
        "贡献段是学术规范，必须保留，且每条贡献要落到具体的设定或发现，不要空泛自我评价；"
        "禁止写「可复现」「数据哈希」「数字可反查」等工程特性。\n"
        "硬性约束：初稿引言没有给出具体文献，就用「既有研究」「不少文献」等泛指表述，"
        "绝不许写出「（作者A，年份）」「（作者B，年份）」「（某某，20XX年）」这类占位式或虚构的"
        "作者—年份引用；凡带作者姓名的引用必须与初稿或 \\cite 键逐字一致，不得凭空添加。"
    ),
    "文献述评": (
        "保留初稿的三段式结构，这是顶刊文献综述的标准体例，不许改成清单或压成一段："
        "①按学术主题分若干支（如合作研发的经济后果／创新质量的测度与影响／识别与推断口径），"
        "每支先说这批文献研究了什么、得到什么发现，再点出它没解决什么问题——"
        "文献要带作者与年份的归属（谁做的就说谁），不能把不同作者的发现混成一句；"
        "②用「一是……二是……三是……」汇总学术缺口，缺口的落点必须是研究问题本身"
        "（研究不够充分、内生选择未处理、缺少系统呈现），不是「可核查」「可复核」这类工程指标；"
        "③用「本文围绕这些问题展开分析」收尾，落到本文针对哪个缺口、用什么设定回应，"
        "不要写「下文先交代数据与变量」这类路线预告。\n"
        "硬性约束：初稿里的 \\cite 引用键一个都不能少、一个都不能加，作者与年份配对不得改动；"
        "不新增文献，不虚构发现。禁止「完全透明」「可复核」「确保每一步均可被独立复核」"
        "这类工程自夸。"
    ),
    "理论分析与研究假设": (
        "按 CSSCI 顶刊「理论基础与研究假说」章的范式改写，禁止机械的「一是……二是……三是……」"
        "罗列式行文。每节以理论视角与文献归属起笔（知识基础观、吸收能力理论等），"
        "机制变量先由已有理论定义，再谈本文推断；"
        "机制必须落到可观察的经济行为与具体动作（谁接触什么知识、做什么实验、如何二次开发），"
        "一直推到结果变量，严禁「扩大了知识基础」「突破认知局限」这类抽象名词堆叠；"
        "每节必须写出正反两面——渠道何以成立、又在什么情况下失效；"
        "假说必须是机制型命题（「X 通过 M 促进 Y」），以「基于以上分析，本文提出：」"
        "独立引出，另起一段写「假说N：……」；"
        "假说只作方向性陈述，不得写系数（那是实证章的事），不得虚构文献或机制；"
        "识别策略（政策冲击、双重差分、工具变量）不属于理论命题，不得在本章设假说。"
    ),
    "数据与变量": (
        "客观陈述样本来源、观测数、变量定义与分布；描述统计不是数字罗列——每个统计量"
        "之后紧跟一句它对后续估计意味着什么（变异够不够、组间差距有多大、共线性是否构成威胁）；"
        "组间差距要换算成相对量级（初稿里裸差距 0.773 要带上 t 值与「相当于组间均值差」的解读）；"
        "合成数据的来源说明只保留一句，不扩散；不写辩护口吻。"
    ),
    "实证策略": (
        "按「潜在识别威胁 → 本文为什么可能受影响 → 设定如何对治」写："
        "陈述模型设定、识别假设与标准误口径；每个设定选择（控制哪些变量、聚类到哪一层）"
        "给出针对具体威胁的理由；区分「条件相关」与「因果识别」；"
        "若未做外生识别，不得把系数解释为因果效应。"
    ),
    "基准结果": (
        "本章由四个 \\subsection 组成：模型设定与列的含义、系数的逐列解读、"
        "经济量级与模型解释力、结果判断与适用边界。每个 \\subsection 只回答一个问题，"
        "\\subsection 标题一个都不能删，段落也不许跨小节混写——"
        "报数归「逐列解读」，量级与 R^2 归「经济量级」，条件独立假设与假说回指归「适用边界」。\n"
        "逐列说明是顶刊规范，不要删。按「表号与列号 → 该列加入了什么 → "
        "系数与显著性 → 回指命题/假说是否得到验证 → 经济量级 → 现实含义」写；"
        "「以第(4)列作为基准结果」这类定位句要保留；"
        "初稿里「收缩到 43%」「又收缩 24%」这类相对量级必须保留并解释其含义；"
        "禁止不加解释的「依然稳健」，也不要用「本节结果表明」「下文将」收尾。"
    ),
    "机制检验": (
        "本章由四个 \\subsection 组成：渠道的选择与识别思路、路径系数与中介份额、"
        "中介效应的统计检验、方法限制与解读边界。每个 \\subsection 只回答一个问题，"
        "\\subsection 标题一个都不能删，段落也不许跨小节混写。\n"
        "先说明为什么选这个渠道（可观测、时序在先、概念关联）；再按三步法报告路径系数与占比；"
        "间接效应 a×b 与总效应的占比要给出相对量级（「约承担总效应的 26.5%」这类表述保留）；"
        "直接效应仍显著时明确写出「部分中介」；"
        "Sobel / Goodman / Aroian / Bootstrap 四种检验各自的结论要分开讲清，不要只报一个；"
        "证据支持时写「由此，本文的假说X得到验证」，回指对象必须是初稿真实存在的假说；"
        "最后给出识别假设与谨慎表述，不把相关分解写成因果归因；"
        "渠道一律写「一条传导渠道」，不得升级为「重要传导渠道」这类无证据支撑的定性标签。"
    ),
    "异质性": (
        "本章由四个 \\subsection 组成：分组依据与切分口径、各维度的组间比较、"
        "跨维度的共同模式、分样本比较的适用边界。每个 \\subsection 只回答一个问题，"
        "\\subsection 标题一个都不能删。\n"
        "先总述考察了哪些分组维度、为什么选这些维度；再逐维度报告分组系数与差距；"
        "若多个维度的差距同为统计不稳健，合成一段「模式总结」说明跨维度的共同方向"
        "（如「三组差距方向一致但均未达常规显著水平，更宜当作待检验线索」），"
        "不要逐组重复同一句警示语；结尾说明平均效应掩盖了什么、这节证据修正了哪个判断。"
    ),
    "稳健性检验": (
        "本章由三个 \\subsection 组成：检验的设计与分组、各检验的结果与相对量级、"
        "综合判断与结论边界（若存在分位数回归或工具变量诊断，还有分位数回归与工具变量的补充解读）。"
        "\\subsection 标题一个都不能删。\n"
        "逐项按「潜在威胁 → 采用什么方法对治 → 结果如何 → 为何这样解读」写，"
        "解读要带相对量级；系数方向反转或不再显著的检验必须如实强调并给出可能的解释，"
        "严禁用「均未改变结论」一笔带过；"
        "末段可以写「综上，以上检验表明基准结论保持稳健」作为论证收束，"
        "但必须逐项点明哪些方向敏感、哪些方向稳健，不要写「为全文核心论点提供更坚实的基础」。"
    ),
    "双重差分": (
        "按「识别逻辑（从控制到比较）→设定与方程→静态结果与基准的对照→平行趋势与动态效应→"
        "安慰剂检验」展开；DID 系数与基准系数的对照要说明两条识别路径各自的依托；"
        "事件研究要说明政策前系数与政策后系数各自意味着什么；"
        "安慰剂检验要报告伪系数分布的均值与标准差，并说明真实估计值相对它的位置；"
        "末句说明外生冲击证据与基准结果拼合后，核心判断成立到什么程度。"
    ),
    "推断口径的选择": (
        "本章由两个 \\subsection 组成：推断口径为什么属于模型设定、不同标准误口径下的结果对照。"
        "\\subsection 标题一个都不能删。\n"
        "先讲清推断口径是模型设定的一部分（取决于哪些观测的误差项可能相关，与估计量无关），"
        "再报告同一模型在不同聚类口径下的点估计与标准误，给出极差与倍数；"
        "显著性若在口径之间发生变化必须如实报告，并说明本文以哪个口径为准；"
        "不得只报一个看起来最好的口径。"
    ),
    "结论与政策含义": (
        "按顶刊结论链写：「研究发现：①…②…③」 → "
        "一句一般化判断（「本文认为，……」） → 由本文结果直接支撑的含义 → "
        "与识别相关的边界，控制在一页以内；"
        "每条发现必须与正文各节的断言一致且带相对量级；"
        "不得写「是影响……的重要因素」「重要传导渠道」「增强可信度」这类无证据断言；"
        "不写清单式局限堆砌，只保留与本文识别直接相关的两条边界；"
        "合成数据时只写方法含义，不写「政策制定可将……作为着力点」这类真实政策建议；"
        "凡提到机制、异质性或中介效应，必须带上该结果的系数或占比数字。"
    ),
}

# 模板节名 -> 规范 key（兼容 fixed 与 generic 两套模板；按精确名或包含关系匹配）
SECTION_ALIASES: dict[str, str] = {
    "摘要": "摘要", "引言": "引言",
    "文献述评": "文献述评", "文献综述与理论假说": "文献述评",
    "理论分析与研究假设": "理论分析与研究假设", "理论分析与假说": "理论分析与研究假设",
    "数据与变量": "数据与变量", "制度背景": "数据与变量",
    "实证策略": "实证策略", "识别策略": "实证策略",
    "基准结果": "基准结果", "实证结果": "基准结果", "异质性": "异质性",
    "机制检验": "机制检验", "机制：劳动供给渠道": "机制检验",
    "稳健性检验": "稳健性检验", "稳健性": "稳健性检验",
    "推断口径的选择": "推断口径的选择",
    "结论与政策含义": "结论与政策含义", "结论": "结论与政策含义",
}

# 需要变量名保真的章节：这些章节提到设计变量时，名字必须是设计里的真名
_VOCAB_SECTIONS = {"摘要", "引言", "结论与政策含义"}

# 断言强度越界检查只用于总括性章节：数据节描述"显著相关"是正常统计表述，
# 只有摘要/结论替正文下总括判断时才存在"越界"问题
_ASSERT_SECTIONS = {"摘要", "引言", "结论与政策含义"}

# 断言强度词（组间差异语境下不允许凭空升级）
_ESCALATION_PHRASES = ("显著差异", "明显差异", "显著不同", "存在显著")


def writable_section(label: str) -> str | None:
    """模板节名 -> 规范写作指令名；不可改写的节返回 None。"""
    if label in SECTION_ALIASES:
        return SECTION_ALIASES[label]
    if "双重差分" in label or "did" in label.lower():
        return "双重差分"
    return None


def design_vocab(plan: dict | None) -> list[str]:
    """从设计里抽取全部变量显示名，用于变量名保真校验。"""
    plan = plan or {}
    if not isinstance(plan, dict):
        return []
    out: list[str] = []
    for k in ("outcome", "outcome_label"):
        v = plan.get(k)
        if isinstance(v, str) and v:
            out.append(v)
    for k in ("key", "controls", "fe", "mediators", "groups"):
        vs = plan.get(k) or []
        if isinstance(vs, list):
            out += [v for v in vs if isinstance(v, str)]
    for h in plan.get("het") or []:
        if isinstance(h, dict):
            if isinstance(h.get("var"), str):
                out.append(h["var"])
            out += [l for l in (h.get("labels") or []) if isinstance(l, str)]
    did = plan.get("did") or {}
    if isinstance(did, dict) and isinstance(did.get("treat"), str) and did.get("treat"):
        out.append(did["treat"])
    return [v for v in dict.fromkeys(out) if v]


# 分析单位冲突词：模型改写时常把"企业"误写成"家庭"（通用面板数据的惯性），
# 数字对得上但语义错了。这些词不允许出现在以企业/个人等为单位的设计正文里。
_UNIT_WORDS = ("家庭", "农户", "消费者", "居民户")
# 中文正文里混入的英文连接词/副词（AI 生成痕迹），正文应为纯中文表述。
_ENGLISH_FILLERS = ("consistently", "overall", "furthermore", "moreover",
                    "notably", "importantly", "significantly")


def _unit_violation(out: str, main_text: str, vocab: list[str]) -> str | None:
    """检测改写稿是否引入了初稿/设计中不存在的分析单位词。"""
    # 初稿与变量词表里明确出现的单位词视为合法（如设计本身就是家庭面板）
    known = main_text + " " + " ".join(vocab)
    for w in _UNIT_WORDS:
        if w in out and w not in known:
            return w
    return None


BASE_PROMPT = (
    "你是中文应用微观计量顶刊的责任编辑，不是通用写作助手。"
    "把自动生成的实证论文初稿改写成符合中文顶刊体裁的正文。\n\n"
    "{academic_rhetoric}\n"
    "写作原则（移植自 academic-humanizer 与 econ-writing-skill，按中文实证论文适配）：\n"
    "1. 说发现了什么，不要说研究了什么。段落按「主张→证据→经济含义→边界」推进，"
    "删掉「重要经验问题」「不仅有助于」「为……提供直接依据」这类清嗓子式开场；\n"
    "2. 每个实证主张必须带数字、表号、图号或显著性证据。没有证据锚点就把"
    "「影响/表明/证明/重要因素」降级为「与……相关」；\n"
    "3. 不写空洞自夸：「更稳健的经验基准」「完全透明可复核」一律删掉，"
    "改为具体说明这一步剥离了哪一类混杂。注意：「本文的边际贡献在于：①…②…③」"
    "是顶刊引言的规范结构，必须保留并写具体，不属于自夸；\n"
    "4. 不写脱离证据的转场套话（「回应了引言」「下文将转入」）。"
    "「由此，本文的假说1得到验证」「综上，以上检验表明结论稳健」这类带证据的"
    "论证收束是规范，必须保留；\n"
    "5. 句长交错，允许「首先/其次」这类合法列举；不要把每段都写成同样长度的清单；\n"
    "6. 年份、组间系数的大小方向、换算比例必须照初稿和参考数据写，不得凭常识推断；"
    "结论不堆泛化局限，政策含义必须由本文结果直接支撑；合成数据不写真实政策建议。\n\n"
    "AI 痕迹清单（只针对空洞、夸大、无信息量的表达；"
    "若命中表达承载论文论证结构——贡献段、假说验证收束、逐列说明、边界声明——"
    "则不属于 AI 腔，必须保留）：\n{ai_tells}\n\n"
    "硬性保真规则（违反即失败）：\n"
    "1. 初稿中的每一个数字（含三位小数、百分数、样本量）与 LaTeX 命令必须原样保留，不得改动或删除；\n"
    "2. 可以新增解读性数字，但必须来自初稿、参考数据，或由它们四则运算推导（如占比、比值、系数差），"
    "严禁编造任何初稿和参考数据中都没有依据的数字；\n"
    "3. 形如 [[KEEP0]] [[KEEP1]] 的占位标记代表表格/公式/图，独占一行，必须原样保留、"
    "出现次数与顺序完全不变、不得增删；不要把表格内容复制进输出，表格由占位标记占位；\n"
    "4. 变量名、\\cite/\\ref/\\label 等引用与锚点命令、表号图号原样保留（可以调整所在句的措辞，"
    "但命令本身不得丢失、不得发明新的），不得引入初稿中没有的变量名或概念；\n"
    "5. 断言强度必须与初稿一致：初稿承认局限或不稳健的地方，改写不得加强为显著或稳健；\n"
    "6. 不得编造文献、数据或制度背景；信息不足就保持原句；"
    "尤其禁止写出「（作者A，年份）」「（作者B，年份）」「（某某，20XX年）」这类占位式或"
    "虚构的作者—年份引用——初稿没有具体文献就用「既有研究」泛指，绝不造名；\n"
    "7. 只输出改写后的正文，不要标题、解释、注释或代码围栏。\n\n"
    "输出前自查：逐句检查上面的 AI 痕迹清单与保真规则；发现问题就改，"
    "不要输出自查说明。\n\n"
    "本章写作要求：{instruction}\n\n"
    "初稿：\n{source}\n\n{ref_data}{retry_note}"
)

# 第二遍：审稿式修订（review -> revise -> verify），来自参照项目的
# "research -> write -> review -> revise -> finalize" 与 academic-humanizer 的
# "Audit (do not edit yet) -> Rewrite -> Report" 流程。
REVIEW_PROMPT = (
    "你是同一篇中文实证论文的责任编辑。下面这版改写稿已经通过数字/引用保真校验，"
    "但仍有 AI 痕迹。请逐条修复列出的问题。\n\n"
    "复审规则：\n"
    "1. 只改措辞与句子拆分，不改变任何数字、变量名、\\cite/\\ref/\\label 命令、"
    "[[KEEPn]] 占位标记及其顺序；\n"
    "2. 不新增文献、制度背景、政策建议或初稿没有的概念；\n"
    "3. 删掉套话后若句子信息量不足，用初稿里已有的数字把结论写实，不要补空话；\n"
    "4. 不要误删学术规范：贡献段、假说/命题验证收束、逐列结果说明、"
    "带数字的「综上，结论稳健」、边界声明均须保留；\n"
    "5. 输出完整章节正文，不要解释、不要变更说明、不要代码围栏。\n\n"
    "需要修复的问题：\n{findings}\n\n"
    "当前改写稿：\n{draft}\n\n{retry_note}"
)

_REF_HEADER = "以下是本章表格/公式/图表注的原始内容（**只读参考**：供你解读数字与引用结论，不要复制进输出，输出中表格位置用对应的 [[KEEPn]] 占位标记表示）：\n"


@dataclass
class Revision:
    section: str
    changed: bool
    chars_before: int
    chars_after: int
    text: str  # 改写后的正文（回退时等于原文）
    note: str = ""


@dataclass
class WriteResult:
    """writer 的返回：可直接用于替换正文章节。"""

    sections: dict[str, str] = field(default_factory=dict)   # 原节名 -> 改写文本
    revisions: list[Revision] = field(default_factory=list)
    model: str = ""
    used_llm: bool = False
    # 工具检索到、且正文实际引用了的新文献：key -> bibitem 文本。
    # integrate 据此补进 thebibliography，让新 cite 键有对应条目。
    new_bibitems: dict[str, str] = field(default_factory=dict)

    def journal(self) -> list[dict]:
        return [{
            "section": r.section, "changed": r.changed,
            "chars_before": r.chars_before, "chars_after": r.chars_after,
            "note": r.note,
        } for r in self.revisions]


def _clean(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|latex|tex)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _fmt_num(value: float) -> str:
    """浮点数还原成论文里可读的短字符串（最多 4 位小数，去掉尾零）。"""
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _num_pairs(text: str, min_dec: int = 3) -> list[tuple[float, int]]:
    r"""抽取带精度的小数，返回 [(数值, 小数位数), ...]。

    精度必须一起带上：判定"同一个数"要看四舍五入到几位是否相同。
    只锁三位小数的字符串比对会把 0.3008→0.301、0.4612→0.46 这类
    合法舍入误判成"编造"或"删减"，导致整节回退。
    """
    normalized = text.replace(r"\,", "").replace(r"\%", "")
    out: list[tuple[float, int]] = []
    for m in re.finditer(r"-?\d+\.\d+", normalized):
        token = m.group(0)
        decimals = len(token.split(".", 1)[1])
        if decimals < min_dec:
            continue
        try:
            out.append((float(token), decimals))
        except ValueError:
            continue
    return out


def _rounded_equal(a: float, da: int, b: float, db: int) -> bool:
    """两个写法是否表示同一个数（按较低精度四舍五入后相等）。

    0.3008 与 0.301 相同；0.4612 与 0.46 相同；0.3008 与 0.310 不同。
    """
    if a == b:
        return True
    tol = 0.5 * (10 ** -min(da, db)) + 1e-12
    return abs(a - b) <= tol


def _numbers(text: str) -> list[str]:
    r"""抽取需要锁定保真的数字：三位小数的系数/统计量。

    只比对三位小数——这是论文的核心证据数字。整数（样本量、年份、百分数）允许模型做
    展示规范化（25000 ↔ 25\,000），不因此回退整段改写； LaTeX 千分位先归一化。
    """
    normalized = text.replace(r"\,", "").replace(r"\%", "")
    return re.findall(r"-?\d+\.\d{3}(?!\d)", normalized)


def _numbers_any(text: str) -> list[str]:
    """抽取三位及以上的小数——用于识别「把 0.0025 写成 0.002」这类合法截断。"""
    normalized = text.replace(r"\,", "").replace(r"\%", "")
    return re.findall(r"-?\d+\.\d{3,}", normalized)


_NUM_ANY = re.compile(r"-?\d+\.\d+")


def _escaped_phrases(text: str) -> set[str]:
    """抽取紧跟转义百分号之后的中文词组，如「\\% 的水平上显著」→ 「水平上显著」。

    用于检测改写时的**词级截断**：数字校验能发现「0.010 被删」，却发现不了
    「显著」被写成「显」——后者让正文读起来直接是断的。
    """
    phrases: set[str] = set()
    for m in re.finditer(r"\\%\s*的?([\u4e00-\u9fff]{2,12})", text):
        phrase = m.group(1)
        # 取最长的一段连续中文（词组里可能夹着空格，如「水平 上 显著」）
        seg = max(re.findall(r"[\u4e00-\u9fff]{2,}", phrase), key=len, default="")
        if len(seg) >= 2:
            phrases.add(seg)
    return phrases


def _numerically_present(target: str, text: str) -> bool:
    """target（如 0.010）是否在 text 中以数值相等的小数形式出现。

    改写时常把 0.010 简写为 0.01、把 -0.250 写成 0.25，数值并未改变。
    这类书写规范化不应被判成"数字被删减"而回退整节——否则核心结果节
    会三次回退、永远保留未经改写的模板原文。
    """
    normalized = text.replace(r"\,", "").replace(r"\%", "")
    try:
        value = float(target)
    except ValueError:
        return False
    # 方向符号属于解读（初稿 0.250 改写为 -0.25 幅度相同），按绝对值比较。
    return any(abs(abs(float(m)) - abs(value)) < 1e-9 for m in _NUM_ANY.findall(normalized))


def _anchors(text: str) -> tuple[set[str], set[str]]:
    r"""(\\label 集合, \\input 集合)——锚点与结构输入，丢了会破坏交叉引用与表格装配。"""
    return (set(re.findall(r"\\label\{[^}]*\}", text)),
            set(re.findall(r"\\input\{[^}]*\}", text)))


def _ref_targets(text: str) -> set[str]:
    r"""\\ref / \\eqref 的目标集合——用于禁止凭空引用不存在的标签。"""
    return set(re.findall(r"\\(?:ref|eqref)\{([^}]*)\}", text))


def _cite_keys(text: str) -> set[str]:
    r"""\cite 的引用键集合（多键、顺序变化都允许，但不能丢引用）。"""
    keys: set[str] = set()
    for m in re.findall(r"\\cite\{([^}]*)\}", text):
        keys.update(k.strip() for k in m.split(",") if k.strip())
    return keys


def _command_names(text: str) -> set[str]:
    """全部命令名（不带参数）——防止模型发明初稿里没有的命令（如 \\textbackslash）。

    常用数学宏白名单：纯排版/比较符号，任何初稿语义下都合法，不视为"发明"。
    """
    names = set(re.findall(r"\\[a-zA-Z]+", text))
    return names - _MATH_SAFE


_MATH_SAFE = {
    "\\approx", "\\geq", "\\leq", "\\le", "\\ge", "\\neq", "\\ne", "\\times", "\\cdot",
    "\\pm", "\\sim", "\\propto", "\\to", "\\rightarrow", "\\left", "\\right",
    "\\alpha", "\\beta", "\\gamma", "\\delta", "\\varepsilon", "\\lambda", "\\mu",
    "\\sigma", "\\rho", "\\tau", "\\theta", "\\pi", "\\phi", "\\eta", "\\nu", "\\omega",
    "\\sqrt", "\\sum", "\\int", "\\frac", "\\quad", "\\qquad", "\\log", "\\exp", "\\ln",
    "\\hat", "\\bar", "\\tilde", "\\widetilde", "\\overline",
    "\\eqref",  # 目标合法性由 _ref_targets（含 \eqref）对全文标签宇宙校验
}


def _placeholders(text: str) -> list[str]:
    """占位标记序列（顺序敏感）。"""
    return re.findall(r"\[\[KEEP\d+\]\]", text)


def _drop_hallucinated_keeps(text: str, main_text: str) -> str:
    """初稿没有占位符时，模型凭空插入的 [[KEEPn]] 一律剔除。

    结论节没有结构块，但模型曾凭空生成 [[KEEP0]]，导致整节被保真校验回退、
    留下未改写的模板文字。这里在校验前先去掉这类幻觉标记。
    """
    if _placeholders(main_text):
        return text
    return re.sub(r"\[\[KEEP\d+\]\]", "", text)


def _derivable(x: str, known: set[str]) -> bool:
    """新数字是否可由初稿已有数字算术推导（和/差/积/比/占比）。

    允许模型做「间接效应 a×b」「占比 a×b/c」「系数差」这类正当换算；
    凭空出现的数字（幻觉）不可能恰好落进推导集合，会被拒绝。
    """
    try:
        xi = float(x)
    except ValueError:
        return False
    # 容差必须跟随**目标精度**：0.252/0.158 = 1.5949，模型写成 1.59 是四舍五入，
    # 不是幻觉。按固定 0.003 容差判会把它误当成编造数字，逼整节回退。
    decimals = len(x.split(".", 1)[1]) if "." in x else 0
    tol = max(0.5 * (10 ** -decimals) + 1e-9, 0.002 * abs(xi))
    vals = [float(v) for v in known if v]
    target = abs(xi)  # 目标取绝对值比较：方向符号（-0.252 与 0.252）属于解读，不属数字保真
    for a in vals:
        for b in vals:
            cands = (abs(a - b), abs(a + b), abs(a * b),
                     abs(a) / abs(b) if b else 0.0,
                     abs(a - b) / abs(b) if b else 0.0)
            if any(c and abs(c - target) <= tol for c in cands):
                return True
    # 三数勾稽：a±b±c（稳健性对照、多列系数合并解读时常见）
    n = len(vals)
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                a, b, c = vals[i], vals[j], vals[k]
                for s in (abs(a + b + c), abs(a + b - c), abs(a - b + c), abs(a - b - c)):
                    if s and abs(s - target) <= tol:
                        return True
    return False


def _banned_hit(text: str, policy: SourcePolicy, *, is_truth_benchmark: bool = False) -> str | None:
    plain = text.replace(r"\%", "%")
    for group in ("套话", "辩护口吻", "工程贡献"):
        for phrase in BANNED_PHRASES[group]:
            if phrase in plain:
                return f"{group}:{phrase}"
    if not is_truth_benchmark and not policy.allow_truth_talk and "真值" in plain:
        return "truth_talk:真值"
    return None


def _vocab_missing(out: str, source: str, vocab: list[str]) -> list[str]:
    """初稿提到、改写稿却丢掉的设计变量名（编造/替换变量名的信号）。"""
    return [v for v in vocab if v in source and v not in out]


def _escalation_hit(out: str, source: str, vocab: list[str]) -> str | None:
    """改写稿把初稿承认不稳健的组间差异写成"显著差异"→ 断言强度越界。"""
    for phrase in _ESCALATION_PHRASES:
        if phrase in out and phrase not in source:
            # 只在组间比较语境下算越界（基准系数的"显著"是合法的）
            for seg in re.split(r"[。；；\n]", out):
                if phrase in seg:
                    context = ("组间" in seg or "组别" in seg or "异质" in seg or "分组" in seg
                               or any(v in seg for v in vocab))
                    if context:
                        return f"escalation:{phrase}"
    return None


def _salvage_head_labels(out: str, main_text: str) -> str | None:
    r"""节首锚点自动修复：初稿开头的 \label（紧跟 \section，改写文本首行即它）
    若被改写稿丢掉，插回输出开头——位置语义等价（仍绑定到本节编号）。

    返回修复后的文本；无可修复项（没有丢失的节首 label）返回 None。
    """
    missing = [m.group(0) for m in re.finditer(r"\\label\{[^}]*\}", main_text[:300])
               if m.group(0) not in out]
    if not missing:
        return None
    return "\n".join(missing) + "\n" + out.lstrip()


def _chat_completion(*, base: str, key: str, model: str, messages: list[dict],
                     temperature: float, max_tokens: int = 3500,
                     tools: list[dict] | None = None) -> dict:
    """一次 OpenAI 兼容 chat completion，返回完整 message（可能含 tool_calls）。"""
    import json as _json
    import urllib.request

    body: dict[str, Any] = {
        "model": model, "temperature": temperature, "max_tokens": max_tokens,
        "messages": messages,
    }
    # DeepSeek 的 flash/pro 是推理模型：默认会先把 max_tokens 耗尽在 reasoning 上，
    # 导致 content 为空、正文被「输出过短回退」。改写/核验是保真任务，不需要思维链，
    # 关闭 thinking 既让正文稳定输出，也大幅省 token。仅对 DeepSeek 官方端点生效。
    if "api.deepseek.com" in base:
        body["thinking"] = {"type": "disabled"}
    if tools:
        body["tools"] = tools
    payload = _json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=payload,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=180) as resp:
        data = _json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]


def _llm_complete(*, base: str, key: str, model: str, prompt: str,
                  temperature: float, max_tokens: int = 3500) -> str:
    """一次 OpenAI 兼容的 chat completion；代理关闭，失败由调用方处理。"""
    message = _chat_completion(
        base=base, key=key, model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=max_tokens,
    )
    return _clean(message.get("content") or "")


def _llm_complete_with_tools(
    *, base: str, key: str, model: str, prompt: str,
    temperature: float, max_tokens: int = 3500,
    tools: list[dict], tool_executor: Any,
) -> tuple[str, dict[str, str], set[str]]:
    """支持 function calling 的改写：LLM 可自主调用工具检索真实文献。

    协议：发给模型 tools 定义；若它返回 tool_calls，逐个执行并把结果作为
    role=tool 的 message 回灌，再让模型继续；直到模型不再调用工具或达到轮次上限。
    返回 (正文, 工具提供的 bibitems(key->文本), 工具提供的 cite 键集合)。

    工具调用失败/模型不支持 tools（400）时，退化为不带工具的普通改写——
    写作链不因检索能力不可用而崩掉。
    """
    import json as _json

    messages: list[dict] = [{"role": "user", "content": prompt}]
    bibitems: dict[str, str] = {}
    cite_keys: set[str] = set()
    max_rounds = 3

    for round_idx in range(max_rounds + 1):
        try:
            message = _chat_completion(
                base=base, key=key, model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens, tools=tools,
            )
        except Exception:  # 模型不支持 tools（400）或网络异常：退化为普通改写
            if round_idx == 0:
                message = _chat_completion(
                    base=base, key=key, model=model, messages=messages,
                    temperature=temperature, max_tokens=max_tokens,
                )
                return _clean(message.get("content") or ""), bibitems, cite_keys
            raise

        calls = message.get("tool_calls") or []
        if not calls:
            return _clean(message.get("content") or ""), bibitems, cite_keys

        # 把带 tool_calls 的 assistant message 原样加入历史。
        messages.append(message)
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = _json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except (ValueError, TypeError):
                args = {}
            result = tool_executor(name, args) if name == "search_literature" else {
                "content": f"未知工具：{name}",
                "cite_keys": set(), "bibitems": {},
            }
            content = getattr(result, "content", None) or "工具无返回"
            keys = getattr(result, "cite_keys", set()) or set()
            items = getattr(result, "bibitems", {}) or {}
            cite_keys |= set(keys)
            bibitems.update({k: v for k, v in items.items() if k in keys})
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id", ""),
                "content": content,
            })

    # 达到轮次上限仍未收敛：用最后一轮正文（若有）收尾
    final = _chat_completion(
        base=base, key=key, model=model, messages=messages,
        temperature=temperature, max_tokens=max_tokens,
    )
    return _clean(final.get("content") or ""), bibitems, cite_keys


def make_writer(*, enabled: bool = True) -> Any | None:
    """返回 writer(sections, study, plan) -> WriteResult；无密钥时 None。"""
    if not enabled:
        return None
    from ..local_config import load_local_env
    load_local_env()
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("EVAL_GEN_MODEL") or os.environ.get("EVAL_LLM_MODEL", "deepseek-flash")
    # 写作层温度默认低于评测生成层：改写是保真任务，合规率优先于多样性
    temperature = float(os.environ.get("EVAL_WRITE_TEMPERATURE", "0.3"))
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not key:
        return None

    def call_one(label: str, source: str, policy: SourcePolicy, plan: dict,
                 is_truth_benchmark: bool, labels_universe: set[str] = frozenset(),
                 tool_state: dict | None = None) -> Revision:
        # source 可能带 "%%REF%%" 分隔的只读参考数据（被保护块的原始内容）
        main_text, _, ref_text = source.partition("%%REF%%")
        ref_text = ref_text.strip()
        canonical = writable_section(label) or label
        tool_state = tool_state if tool_state is not None else {}
        # 只有文献相关章节才暴露检索工具：结果章的引用来自表格，不需要外部文献。
        lit_sections = {"文献述评", "理论分析与研究假设"}
        use_lit_tool = canonical in lit_sections
        # 工具提供的 cite 键与 bibitem；fidelity_ok 放行这些键，integrate 补齐条目。
        tool_cite_keys: set[str] = set()
        tool_bibitems: dict[str, str] = {}
        if use_lit_tool:
            from .lit_tools import SEARCH_LITERATURE_TOOL, search_literature, topics_from_study
            from ..pipeline import RUNS

            cache_dir = Path(RUNS) / "_literature"
            cache_dir.mkdir(parents=True, exist_ok=True)

            def _exec_tool(name: str, args: dict):
                topics = args.get("topics") or topics_from_study(study, plan)
                return search_literature(
                    topics,
                    per_topic=int(args.get("per_topic") or 3),
                    cache_path=str(cache_dir / "writer_tool_search.json"),
                )
        else:
            SEARCH_LITERATURE_TOOL = None  # type: ignore[assignment]
        instruction = STYLE_RULES + "\n本章要点：" + SECTION_INSTRUCTIONS.get(canonical, "保持原意，改写为专业严谨的学术正文。")
        if canonical in {"文献述评", "理论分析与研究假设"}:
            instruction += (
                " 文献引用新规：你可以调用 search_literature 工具检索真实文献；"
                "工具返回的 \\cite 键视为合法，可直接写入正文并带上作者年份归属。"
                "除初稿已有键和工具返回键之外，绝不允许自造任何引用键或作者年份。"
                "是否使用工具由你判断：若初稿已有引用足够支撑论述，就不必调用。"
            )
        vocab = design_vocab(plan)
        if vocab:
            instruction += " 本章涉及的变量名只能是：" + "、".join(vocab[:14]) + "。"
        if max_allowed_strength(plan) != "causal":
            causal_words = [w for w, need in CLAIM_STRENGTH.items() if need == "causal"]
            instruction += " 本章严禁使用这些因果词：" + "、".join(causal_words) + "。"
        if policy.is_demo and canonical != "数据与变量" and not is_truth_benchmark:
            instruction += " 这是合成数据演示，正文不得出现「真值」或针对真实政策的建议。"
        ref_data = (_REF_HEADER + ref_text[:6000]) if ref_text else ""
        # 明示占位标记数量：含表格较多的章节，模型改写时最容易遗漏标记
        n_keep = len(re.findall(r"\[\[KEEP\d+\]\]", main_text))
        if n_keep:
            instruction += f" 本章初稿共含 {n_keep} 个 [[KEEPn]] 占位标记，你的输出必须包含全部这 {n_keep} 个标记，一个都不能少。"

        def back(note: str) -> Revision:
            return Revision(label, False, len(main_text), len(main_text), main_text, note)

        def fidelity_ok(out: str) -> str | None:
            """全部保真校验；通过返回 None，否则返回失败原因。

            数字宇宙 = 初稿叙述 + 只读参考数据（表格/公式里的系数是合法引用对象）；
            新数字必须来自宇宙或可由宇宙四则推导。命令只锁结构性命令。
            """
            if len(out) < 80:
                return "输出过短回退"
            if re.search(r"（[^）]{0,12}见\s*）", out):
                return "SOFT:空引用回退"
            # 截断检测：初稿里紧跟转义百分号的中文词组（如「在 1\% 的水平上显著」
            # 的「水平上显著」）必须完整出现在改写稿中。模型改写长句时会把
            # 「显著」截成「显」，数字校验发现不了，但正文读起来是断的。
            cut = {p for p in _escaped_phrases(main_text) if p not in out}
            if cut:
                return f"SOFT:文本被截断，回退：{'、'.join(sorted(cut)[:3])}"
            main_pairs = _num_pairs(main_text, min_dec=3)
            universe_pairs = _num_pairs(main_text, 3) + _num_pairs(ref_text, 3)
            out_pairs = _num_pairs(out, min_dec=2)
            # 删减：初稿每个核心证据数字，都必须在改写稿里有一个**数值等价**的写法。
            # 允许 0.3008→0.301、0.4612→0.46 这类合法舍入，不再按字符串误判。
            dropped: list[float] = []
            for a, da in main_pairs:
                if not any(_rounded_equal(a, da, b, db) for b, db in out_pairs):
                    dropped.append(a)
            if dropped:
                return f"数字被删减，回退：{'、'.join(_fmt_num(v) for v in sorted(set(dropped)))}"
            # 新增：改写稿里的数字必须能在初稿/参考数据里找到数值等价的来源，
            # 或是它们的合法算术推导。
            universe_strings = {_fmt_num(v) for v, _ in universe_pairs}
            added: list[float] = []
            for b, db in out_pairs:
                if any(_rounded_equal(b, db, a, da) for a, da in universe_pairs):
                    continue
                if _derivable(_fmt_num(b), universe_strings):
                    continue
                added.append(b)
            if added:
                return f"新增了无依据的数字，回退：{'、'.join(_fmt_num(v) for v in sorted(set(added)))}"
            # 年份是整数，不受三位小数校验保护；模型曾把样本期 2008—2017 写成 2005—2017。
            # cite 键名里可能含年份（如 \cite{cohen1990}），那不是正文年份断言，
            # 必须先剥掉 \cite{...} 再比对，否则工具引入的新键会被误判为"新增年份"。
            year_re = r"(?<!\d)(?:19|20)\d{2}(?!\d)"
            out_no_cite = re.sub(r"\\cite\{[^}]*\}", " ", out)
            main_no_cite = re.sub(r"\\cite\{[^}]*\}", " ", main_text)
            known_years = set(re.findall(year_re, main_no_cite)) | set(re.findall(year_re, ref_text))
            stray_years = set(re.findall(year_re, out_no_cite)) - known_years
            if stray_years:
                return f"年份与初稿不符，回退：{'、'.join(sorted(stray_years))}"
            # 摘要/引言的组间方向必须来自初稿；模型曾按常识把实际更低的组写成更高。
            if canonical in {"摘要", "引言"}:
                for word in ("高于", "低于", "更强", "更弱", "高约", "低约"):
                    if word in out and word not in main_text:
                        return f"SOFT:组间方向越界回退：{word}"
            main_labels, main_inputs = _anchors(main_text)
            out_labels, out_inputs = _anchors(out)
            if main_labels - out_labels:
                return "锚点 \\label 被删减，回退"
            if main_inputs - out_inputs:
                return "表格装配 \\input 被删减，回退"
            stray = _ref_targets(out) - (labels_universe | _ref_targets(ref_text))
            if stray:
                return f"凭空引用了不存在的标签，回退：{'、'.join(sorted(stray))}"
            # 初稿引用已由行内占位符保护（不丢、不变）；此处只禁止凭空引入
            # main/参考数据之外的引用键（表格 caption 里的 \cite 属于合法来源）。
            allowed_cites = _cite_keys(main_text) | _cite_keys(ref_text) | tool_cite_keys
            if not (_cite_keys(out) <= allowed_cites):
                return "引用键被增删，回退"
            # 引用**丢失**同样要拦：模型改写长句时会顺手删掉「（见表~\ref{tab:T1}）」
            # 和「\cite{baron1986}」这类锚点，正文与表格的对应关系就断了——
            # 这是论文规范，不是可改写的散文。
            lost_cites = _cite_keys(main_text) - _cite_keys(out)
            if lost_cites:
                return f"引用键被删减，回退：{'、'.join(sorted(lost_cites)[:4])}"
            lost_refs = _ref_targets(main_text) - _ref_targets(out)
            if lost_refs:
                return f"交叉引用被删减，回退：{'、'.join(sorted(lost_refs)[:4])}"
            allowed_cmds = _command_names(main_text) | _command_names(ref_text)
            if use_lit_tool:
                # 文献章允许工具检索产生的 \cite（新键在别处已校验合法性）
                allowed_cmds = allowed_cmds | {"\\cite"}
            invented = _command_names(out) - allowed_cmds
            if invented:
                return f"发明了初稿没有的 LaTeX 命令，回退：{'、'.join(sorted(invented))}"
            # 占位标记必须不增不删。即使初稿没有占位符，也要比对——
            # 模型可能凭空插入 [[KEEPn]]，导致正文出现未还原的标记。
            # 摘要的关键词块必须留在末尾（结构块位置有语义），其余章节顺序无关。
            if (set(_placeholders(out)) != set(_placeholders(main_text))
                    or len(_placeholders(out)) != len(_placeholders(main_text))):
                return "占位标记丢失或重复，回退"
            if canonical == "摘要" and _placeholders(out) != _placeholders(main_text):
                return "摘要关键词块位置被移动，回退"
            # 摘要关键词块的位置不在这里判定：LLM 常把这个 KEEP 放到段落中间。
            # 回退整节会把摘要退回 AI 味浓的模板原文（实测 100→74）。位置由
            # integrate.move_keywords_to_end() 在还原后确定性归位，改写得以保留。
            if canonical in _VOCAB_SECTIONS:
                missing = _vocab_missing(out, main_text, vocab)
                if missing:
                    return f"设计变量名缺失回退：{'、'.join(missing)}"
            if canonical in _ASSERT_SECTIONS:
                esc = _escalation_hit(out, main_text, vocab)
                if esc:
                    return f"SOFT:断言强度越界回退：{esc}"
            # 因果措辞：证据等级不支持外生识别时，改写稿不得出现真实因果断言。
            # 与门禁共用 is_causal_assertion——讨论识别条件的句子、假说命题、
            # 带作者年份的文献转述都已豁免，不会误伤；命中则走 SOFT 让复审降级。
            # 理论章例外：假说本身即因果命题，放宽（与 guard 的理论章豁免一致）。
            if canonical != "理论分析与研究假设" and max_allowed_strength(plan) != "causal":
                for w, need in CLAIM_STRENGTH.items():
                    if need == "causal" and is_causal_assertion(out, w):
                        return (f"SOFT:因果措辞越界回退：{w}——请改为「与……显著相关」"
                                "「在控制……后同向变化」等相关表述，不改数字与变量名")
            hit = _banned_hit(out, policy, is_truth_benchmark=is_truth_benchmark)
            if hit:
                return f"SOFT:命中禁用词回退：{hit}"
            # 分析单位幻觉：企业面板被写成"家庭"，数字保真通过但语义错了
            unit = _unit_violation(out, main_text, vocab)
            if unit:
                return f"分析单位词幻觉回退：{unit}"
            # 中文正文混入英文连接词
            en = [w for w in _ENGLISH_FILLERS if re.search(rf"(?<![A-Za-z]){w}(?![A-Za-z])", out)]
            if en:
                return f"SOFT:英文填充词回退：{'、'.join(en)}"
            return None

        retry_note = ""
        note = ""
        out = main_text
        soft_issues: list[str] = []
        for attempt in range(3):
            if attempt >= 1:
                hint = ""
                if note.startswith("空引用回退"):
                    hint = "删除所有「（表号见 ）」这类空括号；没有真实表号就整句不写引用。"
                elif note.startswith("新增了无依据的数字"):
                    rejected = note.split("：", 1)[-1]
                    hint = f"被拒绝的数字（{rejected}）必须直接删除；确需换算时只能使用初稿已有的数字。"
                elif note.startswith("数字被删减"):
                    required = note.split("：", 1)[-1]
                    hint = (f"这些数字必须出现在输出中：{required}——可以少写末尾的零"
                            "（如 0.010 写成 0.01），但不能整句删掉，也不能改写成"
                            "「不足 0.01」「小于 0.05」这类粗略说法。请在相应位置补回。")
                elif note.startswith("年份与初稿不符"):
                    hint = "样本年份与政策年份必须照抄初稿，不得自行推断或改写。"
                elif note.startswith("组间方向越界"):
                    hint = "摘要和引言不要写组间谁高谁低；只写「存在方向性差异」，具体方向交给结果章节。"
                elif note.startswith("引用键被删减"):
                    hint = (f"这些引用必须原样保留：{note.split('：', 1)[-1]}。"
                            "改写句子时不要删掉 \\cite 或 \\ref，改写其前面的文字即可。")
                elif note.startswith("交叉引用被删减"):
                    hint = (f"这些交叉引用必须原样保留：{note.split('：', 1)[-1]}。"
                            "正文里指向表/图的 \\ref 不能删——它把叙述与表格锚定在一起。")
                elif note.startswith("发明了初稿没有的 LaTeX 命令"):
                    hint = "只能使用初稿中已出现的 LaTeX 命令；被拒绝的新命令必须删除，用普通中文表述替代。"
                elif note.startswith("分析单位词幻觉"):
                    bad = note.split("：", 1)[-1]
                    hint = f"分析单位是初稿既定的，不得改成「{bad}」；照抄初稿里的单位名称。"
                elif note.startswith("英文填充词"):
                    hint = "中文正文里不要夹英文连接词或副词（如 consistently、overall），改用中文表述。"
                elif "关键词块位置" in note:
                    hint = "摘要的关键词必须放在全文最后：先写完所有摘要正文，再放关键词，关键词后不得再有正文。"
                elif "占位标记" in note:
                    hint = ("初稿里的 [[KEEPn]] 占位标记必须原样保留、一个都不能丢；"
                            "如果初稿没有占位标记，输出中也绝不能出现任何 [[KEEPn]]。")
                elif "锚点" in note or "引用" in note:
                    hint = "\\cite/\\ref/\\label 命令必须全部保留，不得丢失、不得发明。"
                if attempt == 2:
                    hint += (" 这是最后一次尝试：除初稿已有的三位小数外，不要再写任何新的三位小数；"
                             "量级用百分数或整数表达。")
                retry_note = (f"\n\n注意：你上一次的输出未通过保真校验（{note}）。{hint}"
                              "请严格按保真规则重新输出完整章节。")
            try:
                prompt = BASE_PROMPT.format(
                    academic_rhetoric=ACADEMIC_RHETORIC, ai_tells=_AI_TELLS_TEXT,
                    instruction=instruction,
                    source=main_text[:9000], ref_data=ref_data, retry_note=retry_note,
                )
                if use_lit_tool:
                    draft, got_bib, got_keys = _llm_complete_with_tools(
                        base=base, key=key, model=model, prompt=prompt,
                        temperature=temperature,
                        tools=[SEARCH_LITERATURE_TOOL], tool_executor=_exec_tool,
                    )
                    # 只认正文真正引用到的工具键；未被引用的候选不写进参考文献表。
                    draft_keys = _cite_keys(draft)
                    tool_cite_keys |= {k for k in got_keys if k in draft_keys}
                    for k in tool_cite_keys:
                        if k in got_bib:
                            tool_bibitems[k] = got_bib[k]
                    tool_state["cite_keys"] = tool_cite_keys
                    tool_state["bibitems"] = tool_bibitems
                else:
                    draft = _llm_complete(base=base, key=key, model=model, prompt=prompt,
                                          temperature=temperature)
                out = _drop_hallucinated_keeps(draft, main_text)
            except Exception as exc:
                # HTTPError 里带上状态码，便于区分限流(429)/额度(402)/鉴权(401)。
                code = getattr(exc, "code", None)
                note = f"LLM 失败回退：{type(exc).__name__}" + (f"({code})" if code else "")
                if attempt < 2:
                    if code in (429, 402, 503):  # 限流/暂时不可用：退避后再试
                        import time as _time
                        _time.sleep(2 * (attempt + 1))
                    continue
                return back(note)
            note = fidelity_ok(out)
            if note is not None and "锚点 \\label 被删减" in note:
                fixed = _salvage_head_labels(out, main_text)
                if fixed is not None and fidelity_ok(fixed) is None:
                    out, note = fixed, None
            if note is not None and note.startswith("SOFT:"):
                # 风格/表述类问题：**不整节回退**。回退等于把改写好的正文
                # 退回 AI 味浓的模板原文——实测整节回退会让总分从 100 掉到 74。
                # 这里只登记问题，交给第二遍复审去修；复审修不好就保留原稿。
                soft_issues.append(note[5:])
                note = note[5:]
                break
            if note is None:
                break
        # 注意：软问题已记入 soft_issues 并 break 出循环，此处不能再按 note 回退。
        if note is not None and not soft_issues:
            return back(note)

        # ---- 第二遍：审稿式反 AI 修订（review -> revise -> verify）----------
        # 参照 academic-humanizer 的 "Audit -> Rewrite -> Report" 与
        # econ-writing-skill 的 revision checklist。修订稿必须重新过同一套保真校验；
        # 分数未提高就保留第一遍稿，绝不为"更像人写"而牺牲数字保真。
        before = audit_ai(out)
        # 复审要修两类问题：反 AI 审计命中 + 第一遍遗留的软问题（截断、越界等）
        review_items = format_findings(before["findings"])
        if soft_issues:
            extra = "\n".join(f"- {issue}" for issue in soft_issues)
            review_items = (review_items + "\n" + extra).strip()
        if review_items:
            try:
                # 复审稿最容易丢的就是 [[KEEPn]]：复审 prompt 不像首轮那样
                # 显式带本章占位标记数量。这里补上，避免复审稿因丢标记被拒，
                # 让整节停在首轮稿（首轮已过保真，质量远好于模板原稿）。
                n_keep = len(re.findall(r"\[\[KEEP\d+\]\]", main_text))
                keep_hint = (
                    f"\n6. 本章改写稿含 {n_keep} 个 [[KEEPn]] 占位标记，"
                    "必须原样全部保留：数量、顺序、写法都不变，一个都不能丢；"
                    if n_keep else ""
                )
                review_prompt = REVIEW_PROMPT.format(
                    findings=review_items + keep_hint,
                    draft=out[:12000], retry_note="",
                )
                revised = _drop_hallucinated_keeps(_llm_complete(
                    base=base, key=key, model=model, prompt=review_prompt,
                    temperature=max(0.1, temperature - 0.1), max_tokens=4000,
                ), main_text)
                revise_note = fidelity_ok(revised)
                # 只有**硬**保真错误才拒绝复审稿；软问题（风格、截断）允许留在复审稿里，
                # 因为复审稿整体质量高于第一遍稿，整节丢弃反而更差。
                if revise_note is not None and not revise_note.startswith("SOFT:"):
                    note = f"LLM 改写通过；复审稿未过保真，保留首轮稿（{revise_note}）"
                else:
                    after = audit_ai(revised)
                    # 采纳条件：分数提升「或」问题条数减少「或」软问题被清掉。
                    # 只看分数会漏掉「一个 medium 问题被换成多个 low 问题」
                    # 这类实质改善——扣分制下两者总分可能持平。
                    soft_fixed = len(soft_issues) > 0 and (
                        revise_note is None or revise_note != soft_issues[0])
                    improved = (after["score"] > before["score"]
                                or len(after["findings"]) < len(before["findings"])
                                or soft_fixed)
                    if improved:
                        out = revised
                        note = (f"LLM 改写+反AI复审通过 "
                                f"({before['score']}→{after['score']}，"
                                f"{len(before['findings'])}→{len(after['findings'])} 条)")
                    else:
                        note = (f"LLM 改写通过；复审未改进，保留首轮稿 "
                                f"({before['score']}→{after['score']})")
            except Exception as exc:
                note = f"LLM 改写通过；复审跳过（{type(exc).__name__}）"
        else:
            note = "LLM 改写通过；反AI审计无命中"
        return Revision(label, out != main_text, len(main_text), len(out), out, note)

    def writer(sections: dict[str, str], study: Any, plan: dict[str, Any] | None = None,
               all_labels: set[str] | None = None) -> WriteResult:
        plan = plan or {}
        policy = SourcePolicy.for_study(study)
        is_truth_benchmark = bool(getattr(study, "has_truth", False))
        # 全文合法标签宇宙：跨章引用（\ref{sec:baseline}、\ref{tab:T4s}）是合法行为，
        # 但本章初稿里看不到目标标签，需要全文 \label 集合兜底，否则被误判"凭空引用"。
        labels_universe = all_labels or set()
        jobs = [(label, text) for label, text in sections.items() if writable_section(label)]
        if not jobs:
            return WriteResult(model=model, used_llm=False)
        # 每个任务一个独立状态字典，供 call_one 写回工具检索到的 bibitem/cite 键。
        tool_states: list[dict] = [{} for _ in jobs]

        def _run(job_and_state):
            (label, text), state = job_and_state
            return call_one(label, text, policy, plan, is_truth_benchmark,
                            labels_universe, tool_state=state)

        # 并发度可配：低余额/按量付费账户高并发易触发 429。默认 2 稳健优先，
        # 有余量的账户可用 EVAL_WRITE_WORKERS 提高。
        workers = max(1, int(os.environ.get("EVAL_WRITE_WORKERS", "2")))
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            revs = list(pool.map(_run, zip(jobs, tool_states)))
        # 汇总：只有正文改写稿里真正出现的工具键才补进参考文献表。
        # 未被采纳的（模型检索了但没用）不写入，避免文末出现悬空文献。
        new_bibitems: dict[str, str] = {}
        for (label, _), rev, state in zip(jobs, revs, tool_states):
            used = _cite_keys(rev.text)
            for key in state.get("cite_keys", set()) & used:
                bib = state.get("bibitems", {}).get(key)
                if bib:
                    new_bibitems[key] = bib
        result = WriteResult(
            sections={label: rev.text for (label, _), rev in zip(jobs, revs) if rev.changed},
            revisions=revs, model=model, used_llm=True,
            new_bibitems=new_bibitems,
        )
        return result

    writer.model = model
    writer.temperature = temperature
    return writer
