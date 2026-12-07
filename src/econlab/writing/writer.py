r"""B 定位写作层：按章节用 LLM 把模板初稿改写成标准实证论文口吻。

与 tests/benchmark/llm_writer.py 的区别：
- 那个服务于评测（改 sections 供评分），这个服务于**真实论文产物**（写回 main.tex）；
- 这个受 contracts 约束：锁定数字、禁因果越界、按数据来源切换、演示标注下沉。

设计原则（不造假 / 可追溯 / 保真 / 可回退）：
1. 只改写措辞与结构，所有数字与 LaTeX 命令原样保留（prompt + 后处理双保险）；
2. 表格/公式/图以 [[KEEPn]] 占位符保护，叙述文字围绕它们重写，占位符必须按原序还原；
3. 设计变量名保真：改写不得引入设计之外的变量名，也不得丢掉初稿提到的设计变量；
4. 断言强度保真：初稿承认不稳健的结论不得被改写成"显著差异"，稳健性检验的方向
   反转不得被"均未改变结论"掩盖；
5. 任何校验不过 → 回退到原模板，绝不阻塞论文构建；
6. 每章输出附"改动台账"，写到 paper/revision_journal.json。
"""

from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .contracts import BANNED_PHRASES, CLAIM_STRENGTH, SourcePolicy, max_allowed_strength

# 全局行文规范（提炼自用户提供的标准参考论文：He, Li & Xu, Corporate Liquidity
# and Debt Buybacks）——所有章节共用：
# A. 系数三步解读法：①报告系数与显著性 → ②换算成现实单位（标准差/百分点）→
#    ③与无条件均值或样本基准比较，给出相对量级（「约为样本均值的 x%」）；
# B. 设定决策必须给数据理由，禁止套话（「出于惯例」「通常做法」都不许）；
# C. 每节末尾闭环：一句话说明本节证据接回了引言里的哪个判断、与前后节如何衔接；
# D. 不用空泛形容词，凡说「较大/较小/稳健」，必须带分母基准或检验数字。
STYLE_RULES = (
    "行文规范（严格遵守）："
    "A. 系数解读三步走——先报系数与显著性，再换算成现实单位，最后与样本基准"
    "（均值或无条件频率）比较给出相对量级，如「每变动一个标准差约变动 0.142 个标准差，"
    "约为其样本标准差的 14%」；"
    "B. 每个设定决策（控制变量、聚类层级、样本取舍）给出数据层面的理由，不许写「通常」「惯例」；"
    "C. 每节最后一句是闭环句：本节证据回应了引言提出的哪个问题、与后一节如何衔接；"
    "D. 「较大」「稳健」这类判断必须附带数字依据，不许空泛。"
)

# 章节规范名 -> 写作指令（按标准实证论文的修辞结构组织）
SECTION_INSTRUCTIONS: dict[str, str] = {
    "摘要": (
        "按「研究问题→数据与方法→主要发现→结论与边界」四层改写，控制在 400 字内；"
        "发现用（1）（2）（3）分点；每一条发现都必须与初稿的断言强度完全一致——"
        "初稿说统计上不稳健的，不得写成显著差异。"
    ),
    "引言": (
        "按「现实问题与重要性→识别困难→本文做法→主要发现→边际贡献→结构安排」展开；"
        "发现预告必须与初稿的断言强度一致（初稿未断言显著的组间差异不得写成显著）；"
        "主要发现要带量级（相对基准的比例）；"
        "贡献只写知识发现，禁止写「可复现」「数据哈希」「数字可反查」等工程特性。"
    ),
    "文献述评": (
        "按主题而非作者组织，必须形成「既有研究进展→尚未解决的问题（缺口）→本文如何切入」的缺口链；"
        "禁止「作者A发现…作者B发现…」的报菜名写法；不新增文献，保留原有引用；"
        "禁止「本文不追求…」「由作者另行补充」这类辩解式表述，结尾直接落在本文的切入点上。"
    ),
    "数据与变量": (
        "客观陈述样本来源、观测数、变量定义与分布；描述统计不是数字罗列——每个统计量"
        "之后紧跟一句它对后续估计意味着什么（变异够不够、组间差距有多大、共线性是否构成威胁）；"
        "组间差距要换算成相对量级（初稿里裸差距 0.773 要带上 t 值与「相当于组间均值差」的解读）；"
        "合成数据的来源说明只保留一句，不扩散；不写辩护口吻。"
    ),
    "实证策略": (
        "陈述模型设定、识别假设与标准误口径；每个设定选择（控制哪些变量、聚类到哪一层）"
        "给出数据层面的理由；区分「条件相关」与「因果识别」；"
        "若未做外生识别，不得把系数解释为因果效应。"
    ),
    "基准结果": (
        "按标准实证论文的结果段写法：先一句说明这张表回答什么问题；再按列递进——"
        "每一列加入了什么、系数为何变化、变化意味着哪一类混杂被剥离"
        "（初稿里「收缩到 43%」「又收缩 24%」这类相对量级表述必须保留并解释其含义）；"
        "然后报告主设定的经济含义：按三步法给出标准差解读与相对量级；末句闭环到下一节。"
        "禁止逐列报菜名，禁止不加解释的「依然稳健」。"
    ),
    "机制检验": (
        "先说明为什么选这个渠道（可观测、时序在先、概念关联）；再按三步法报告路径系数与占比；"
        "间接效应 a×b 与总效应的占比要给出相对量级（「约承担总效应的 26.5%」这类表述保留）；"
        "直接效应仍显著时明确写出「部分中介」；最后必须给出识别假设与相应的谨慎表述，"
        "不把相关分解写成因果归因；末句闭环：这一渠道证据与基准关联如何拼合。"
    ),
    "异质性": (
        "先总述考察了哪些分组维度、为什么选这些维度；再逐维度报告分组系数与差距；"
        "若多个维度的差距同为统计不稳健，合成一段「模式总结」说明跨维度的共同方向"
        "（如「三组差距方向一致但均未达常规显著水平，更宜当作待检验线索」），"
        "不要逐组重复同一句警示语；结尾闭环：平均效应掩盖了什么、这节证据修正了前面的哪个判断。"
    ),
    "稳健性检验": (
        "逐项说明每个检验「改变了什么→结果如何→为何这样解读」，解读要带相对量级；"
        "系数方向反转或不再显著的检验必须如实强调并给出可能的解释，"
        "严禁用「均未改变结论」一笔带过；末段归纳哪些方向敏感、哪些方向稳健，"
        "并闭环说明这对基准结论的可信度意味着什么。"
    ),
    "双重差分": (
        "按「识别逻辑（从控制到比较）→设定与方程→静态结果与基准的对照→平行趋势与动态效应→"
        "安慰剂检验」展开；DID 系数与基准系数的对照要说明两条识别路径各自的依托；"
        "事件研究要说明政策前系数与政策后系数各自意味着什么；"
        "安慰剂检验要报告伪系数分布的均值与标准差，并说明真实估计值相对它的位置；"
        "末句闭环：外生冲击证据与基准结果拼合后，核心判断成立到什么程度。"
    ),
    "结论与政策含义": (
        "按「主要发现→研究边界→含义」三段改写；每一条发现都必须与正文各节的断言一致——"
        "正文承认不稳健的组间差异，结论不得写「显著差异」；稳健性检验有方向反转的，"
        "不得写「均未改变结论」；发现要带相对量级。合成数据时只写方法含义，不写真实政策建议；"
        "保留原有的局限说明。"
    ),
}

# 模板节名 -> 规范 key（兼容 fixed 与 generic 两套模板；按精确名或包含关系匹配）
SECTION_ALIASES: dict[str, str] = {
    "摘要": "摘要", "引言": "引言",
    "文献述评": "文献述评", "文献综述与理论假说": "文献述评",
    "数据与变量": "数据与变量", "制度背景": "数据与变量",
    "实证策略": "实证策略", "识别策略": "实证策略",
    "基准结果": "基准结果", "实证结果": "基准结果", "异质性": "异质性",
    "机制检验": "机制检验", "机制：劳动供给渠道": "机制检验",
    "稳健性检验": "稳健性检验", "稳健性": "稳健性检验",
    "推断口径的选择": "稳健性检验",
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


BASE_PROMPT = (
    "你是中文经济学顶刊的责任编辑，把一份自动生成的实证论文初稿改写为专业、严谨的正文。\n"
    "硬性保真规则（违反即失败）：\n"
    "1. 初稿中的每一个数字（含三位小数、百分数、样本量）与 LaTeX 命令必须原样保留，不得改动或删除；\n"
    "2. 可以新增解读性数字，但必须来自初稿、参考数据，或由它们四则运算推导（如占比、比值、系数差），"
    "严禁编造任何初稿和参考数据中都没有依据的数字；\n"
    "3. 形如 [[KEEP0]] [[KEEP1]] 的占位标记代表表格/公式/图，独占一行，必须原样保留、"
    "出现次数与顺序完全不变、不得增删；不要把表格内容复制进输出，表格由占位标记占位；\n"
    "4. 变量名、\\cite/\\ref/\\label 等引用与锚点命令、表号图号原样保留（可以调整所在句的措辞，"
    "但命令本身不得丢失、不得发明新的），不得引入初稿中没有的变量名或概念；\n"
    "5. 断言强度必须与初稿一致：初稿承认局限或不稳健的地方，改写不得加强为显著或稳健；\n"
    "6. 不得编造文献、数据或制度背景；信息不足就保持原句；\n"
    "7. 只输出改写后的正文，不要标题、解释、注释或代码围栏。\n\n"
    "本章写作要求：{instruction}\n\n"
    "初稿：\n{source}\n\n{ref_data}{retry_note}"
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


def _numbers(text: str) -> list[str]:
    r"""抽取需要锁定保真的数字：三位小数的系数/统计量。

    只比对三位小数——这是论文的核心证据数字。整数（样本量、年份、百分数）允许模型做
    展示规范化（25000 ↔ 25\,000），不因此回退整段改写； LaTeX 千分位先归一化。
    """
    normalized = text.replace(r"\,", "").replace(r"\%", "")
    return re.findall(r"-?\d+\.\d{3}(?!\d)", normalized)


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


def _derivable(x: str, known: set[str]) -> bool:
    """新数字是否可由初稿已有数字算术推导（和/差/积/比/占比）。

    允许模型做「间接效应 a×b」「占比 a×b/c」「系数差」这类正当换算；
    凭空出现的数字（幻觉）不可能恰好落进推导集合，会被拒绝。
    """
    try:
        xi = float(x)
    except ValueError:
        return False
    vals = [float(v) for v in known if v]
    tol = max(0.0005, 0.002 * abs(xi))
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


def make_writer(*, enabled: bool = True) -> Any | None:
    """返回 writer(sections, study, plan) -> WriteResult；无密钥时 None。"""
    if not enabled:
        return None
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.siliconflow.cn/v1")
    model = os.environ.get("EVAL_GEN_MODEL") or os.environ.get("EVAL_LLM_MODEL", "deepseek-ai/DeepSeek-V3.2")
    # 写作层温度默认低于评测生成层：改写是保真任务，合规率优先于多样性
    temperature = float(os.environ.get("EVAL_WRITE_TEMPERATURE", "0.3"))
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not key:
        return None

    def call_one(label: str, source: str, policy: SourcePolicy, plan: dict,
                 is_truth_benchmark: bool, labels_universe: set[str] = frozenset()) -> Revision:
        # source 可能带 "%%REF%%" 分隔的只读参考数据（被保护块的原始内容）
        main_text, _, ref_text = source.partition("%%REF%%")
        ref_text = ref_text.strip()
        canonical = writable_section(label) or label
        instruction = STYLE_RULES + "\n本章要点：" + SECTION_INSTRUCTIONS.get(canonical, "保持原意，改写为专业严谨的学术正文。")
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
            main_nums = set(_numbers(main_text))
            universe = main_nums | set(_numbers(ref_text))
            out_nums = set(_numbers(out))
            dropped = main_nums - out_nums
            if dropped:
                return f"数字被删减，回退：{'、'.join(sorted(dropped))}"
            added = [n for n in (out_nums - universe) if not _derivable(n, universe)]
            if added:
                return f"新增了无依据的数字，回退：{'、'.join(added)}"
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
            if not (_cite_keys(out) <= _cite_keys(main_text) | _cite_keys(ref_text)):
                return "引用键被增删，回退"
            invented = _command_names(out) - (_command_names(main_text) | _command_names(ref_text))
            if invented:
                return f"发明了初稿没有的 LaTeX 命令，回退：{'、'.join(sorted(invented))}"
            # 占位标记按编号还原（顺序无关），只需不增不删；整块标记数量多且集中，
            # 行内标记随句式重组换位是正常改写行为，逐一比对位置会误杀。
            if _placeholders(main_text) and (set(_placeholders(out)) != set(_placeholders(main_text))
                                             or len(_placeholders(out)) != len(_placeholders(main_text))):
                return "占位标记丢失或重复，回退"
            if canonical in _VOCAB_SECTIONS:
                missing = _vocab_missing(out, main_text, vocab)
                if missing:
                    return f"设计变量名缺失回退：{'、'.join(missing)}"
            if canonical in _ASSERT_SECTIONS:
                esc = _escalation_hit(out, main_text, vocab)
                if esc:
                    return f"断言强度越界回退：{esc}"
            hit = _banned_hit(out, policy, is_truth_benchmark=is_truth_benchmark)
            if hit:
                return f"命中禁用词回退：{hit}"
            return None

        retry_note = ""
        note = ""
        out = main_text
        for attempt in range(2):
            if attempt == 1:
                hint = ""
                if note.startswith("新增了无依据的数字"):
                    hint = "被拒绝的新数字必须直接删除；如确需换算，只能使用初稿已有的数字，并在句中写明换算式。"
                elif note.startswith("数字被删减"):
                    hint = "初稿叙述中的每一个数字都必须原样保留，可以在其后补充解读，但不能省略或改值。"
                elif note.startswith("发明了初稿没有的 LaTeX 命令"):
                    hint = "只能使用初稿中已出现的 LaTeX 命令；被拒绝的新命令必须删除，用普通中文表述替代。"
                elif "占位标记" in note:
                    hint = "所有 [[KEEPn]] 占位标记必须原样保留，一个都不能丢。"
                elif "锚点" in note or "引用" in note:
                    hint = "\\cite/\\ref/\\label 命令必须全部保留，不得丢失、不得发明。"
                retry_note = (f"\n\n注意：你上一次的输出未通过保真校验（{note}）。{hint}"
                              "请严格按保真规则重新输出完整章节。")
            try:
                import json as _json
                import urllib.request

                payload = _json.dumps({
                    "model": model, "temperature": temperature, "max_tokens": 3500,
                    "messages": [{"role": "user", "content": BASE_PROMPT.format(
                        instruction=instruction, source=main_text[:9000],
                        ref_data=ref_data, retry_note=retry_note)}],
                }).encode("utf-8")
                req = urllib.request.Request(
                    base.rstrip("/") + "/chat/completions",
                    data=payload,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=120) as resp:
                    data = _json.loads(resp.read().decode("utf-8"))
                out = _clean(data["choices"][0]["message"]["content"])
            except Exception as exc:
                note = f"LLM 失败回退：{type(exc).__name__}"
                if attempt == 0:
                    continue
                return back(note)
            note = fidelity_ok(out)
            if note is not None and "锚点 \\label 被删减" in note:
                fixed = _salvage_head_labels(out, main_text)
                if fixed is not None and fidelity_ok(fixed) is None:
                    out, note = fixed, None
            if note is None:
                break
        if note is not None:
            return back(note)
        return Revision(label, out != main_text, len(main_text), len(out), out,
                        "LLM 改写并保真通过" if out != main_text else "与原文一致")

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
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            revs = list(pool.map(
                lambda job: call_one(job[0], job[1], policy, plan, is_truth_benchmark,
                                     labels_universe), jobs))
        result = WriteResult(
            sections={label: rev.text for (label, _), rev in zip(jobs, revs) if rev.changed},
            revisions=revs, model=model, used_llm=True,
        )
        return result

    writer.model = model
    writer.temperature = temperature
    return writer
