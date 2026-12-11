"""论文正文采用期刊体例，不退回「解读 / 分析 / 建议」的分析批注体例。

这些是结构门禁：写作模板以后再改，也必须保留摘要/引言的标准结构，
且正文里不能再出现写给分析者看的教程式标签。
"""

from __future__ import annotations

import ast
import inspect
import textwrap

from econlab.report import manuscript_generic as mg


def _src(fn) -> str:
    """取函数源码，去掉 docstring 与整行注释（它们会提到被禁止的旧写法）。"""
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    node = tree.body[0]
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        lines = src.splitlines()
        src = "\n".join(lines[: first.lineno - 1] + lines[first.end_lineno :])
    return "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))


def test_abstract_has_journal_structure():
    """摘要：背景与问题 → 数据与方法 → 研究发现（分点）→ 意义。"""
    s = _src(mg._abstract)
    assert "研究发现" in s
    assert "CN_NUM" in s  # 发现按（一）（二）分点
    assert "参考意义" in s  # 结尾给出研究意义
    # 不再把技术细节堆进摘要
    assert "Sobel" not in s
    assert "选择效应" not in s


def test_intro_has_journal_structure():
    """引言：问题提出 → 方法 → 主要发现 → 边际贡献 → 结构安排。"""
    s = _src(mg._sec_intro)
    assert "主要发现" in s
    assert "边际贡献" in s
    assert "_outline(p)" in s
    # 讲义式开场不该回来
    assert "困难的部分不在估计" not in s
    assert "常被当作已经解决" not in s


def test_conclusion_has_policy_and_limits():
    s = _src(mg._sec_conclusion)
    assert "政策含义" in s
    assert "局限" in s


def test_body_has_no_tutorial_labels():
    """正文各节不得再出现「解读：」「分析：」「建议：」标签或 _reading 调用。"""
    section_fns = [
        mg._sec_data,
        mg._sec_strategy,
        mg._sec_results,
        mg._sec_inference,
        mg._sec_did,
        mg._sec_mech,
        mg._sec_het,
        mg._sec_robust,
        mg._sec_conclusion,
    ]
    for fn in section_fns:
        s = _src(fn)
        assert "_reading(" not in s, f"{fn.__name__} 仍调用 _reading"
        for label in ("解读：", "分析：", "建议："):
            assert label not in s, f"{fn.__name__} 仍含 {label}"


def test_outline_starts_from_second_section():
    """引言是第一节，导览必须从第二节起，且章节顺序与正文一致。

    用 _cn_number(i+2) 而非写死 CN_NUM[i+1]：后者在章节超过十个时会越界
    （实测 run 勾了很多模块时真实触发过）。这里验证"从第二节起"的行为，不锁实现写法。
    """
    from econlab.report.manuscript_generic import _cn_number

    s = _src(mg._outline)
    assert _cn_number(2) == "二"
    assert _cn_number(10) == "十"
    assert _cn_number(11) == "十一"
    assert _cn_number(20) == "二十"
    # 导览从第二节（i+2）起，且用可越界的 _cn_number 而非单字符索引；
    # _cn_number(2)=="二" 已证明第一节之后是"第二节"，不依赖源码里的字面量。
    assert "i + 2" in s
    assert "_cn_number" in s


def test_literature_review_uses_topic_blocks_not_method_stages():
    """文献述评按学术主题分块，缺口是学术问题，不是工程可核查指标。

    旧版按「识别层面/推断层面/证据评价层面」分成三块，把文献综述写成了
    计量工具说明书。此测试锁住三段式体例：主题分块 → 编号缺口 → 本文回应。
    """
    s = _src(mg._sec_literature)
    assert "第一支文献" in s and "第二支文献" in s and "第三支文献" in s
    assert "识别层面" not in s and "推断层面" not in s and "证据评价层面" not in s
    # 缺口用「一是/二是/三是」汇总，落点是研究问题
    assert "一是" in s and "二是" in s and "三是" in s
    # 不能再出现工程自夸
    assert "可复核" not in s and "可核查" not in s and "外部核对" not in s


def test_data_section_uses_academic_not_engineering_voice():
    """数据章按四步链：样本来源 → 变量定义口径 → 描述统计逐项解读 → 综上收束。

    不得出现 panel_info.json 这类工程自述，也不得用「低级」等口语评价。
    """
    s = _src(mg._sec_data)
    assert "样本" in s and "变量定义" in s and "描述性统计" in s
    assert "panel_info" not in s, "数据章残留工程自述"
    assert "低级" not in s, "数据章出现口语化评价"
    assert "综上" in s, "描述统计缺综上收束"


def test_conclusion_numbering_follows_reference():
    """结论按参考范文体例：研究发现「一是/二是」→ 政策含义「其一/其二/其三」。

    政策建议不得用「重要考量因素」这类无证据支撑的定性标签（已被 AI 词表拦截）。
    """
    s = _src(mg._sec_conclusion)
    assert "研究结论" in s
    # 三大块各自成节，架构清晰
    import re as _re
    subs = _re.findall(r"subsection\{+\s*(研究发现|政策含义|研究局限)", s)
    for sub in ("研究发现", "政策含义", "研究局限"):
        assert sub in subs, f"结论章缺小节：{sub}"
    assert "'一二三四五六'[i]}是" in s or "是{t}" in s, "研究发现缺一是/二是编号"
    assert "其一" in s and "其二" in s, "政策建议缺其一/其二编号"
    assert "重要考量因素" not in s, "政策建议含无证据的定性标签"


def test_empirical_sections_echo_hypotheses():
    """机制/DID/异质/稳健四节须回指理论章假说，保持「提出→检验」线索贯通。

    范本每节都回指（H1再次印证/H2得以验证/H3得到验证），旧版只有理论章提出假说、
    基准结果回指H1，后四节全部断线。此测试锁住四条回指。
    """
    echo_for = {
        mg._sec_mech: "H3",
        mg._sec_did: "H1",
        mg._sec_het: "H2",
        mg._sec_robust: "H1",
    }
    for fn, hypo in echo_for.items():
        s = _src(fn)
        assert hypo in s, f"{fn.__name__} 缺对 {hypo} 的回指"


def test_results_echo_hypothesis_without_causal_overreach():
    """基准结果须回指理论章 H1，但用「方向性一致」而非「验证」以免因果越界。"""
    s = _src(mg._sec_results)
    assert "研究假说H1" in s, "基准结果缺假说回指"
    assert "方向性" in s, "假说回指未保持条件相关的审慎口径"


def test_strategy_explains_every_symbol():
    """实证策略按三步链：承接理论章 → 方程 → 逐符号解释（i/t/常数项/系数/误差项）。"""
    s = _src(mg._sec_strategy)
    assert "根据前述理论分析" in s, "估计式缺对理论章的承接"
    for sym in ("下标 $i$", "常数项", "待估参数", "随机扰动项"):
        assert sym in s, f"估计式缺符号解释：{sym}"


def test_theory_section_follows_cssci_top_journal_paradigm():
    """理论章按 CSSCI 顶刊「理论基础与研究假说」范式，而非本科论文的模板行文。

    提炼自《中国工业经济》李玉花等(2024)、唐跃桓等(2026)：
      · 理论视角与文献归属起笔（知识基础观 / 吸收能力理论 + 引用命令）；
      · 机制型假说「X 通过 M 促进 Y」，以「基于以上分析，本文提出：」引出；
      · 正反两面（渠道何以成立 + 何时失效）；
      · 按主效应 → 传导机制 → 边界条件的检验顺序编号。
    旧版「一是/二是」罗列 + 「H：存在正向影响」的空泛假说，是行文奇怪的根源。
    """
    s = _src(mg._sec_theory)
    # 三节对应检验顺序：主效应 → 传导机制 → 边界条件
    assert "合作研发与企业创新质量" in s, "缺主效应小节"
    assert "企业{outcome}}}" in s, "缺机制小节（节标题由机制变量动态构造）"
    assert "合作研发作用效果的边界条件" in s, "缺边界条件小节"
    # 理论视角 + 文献归属起笔
    assert "知识基础观" in s and "吸收能力理论" in s, "理论章缺理论视角"
    assert "cite{{griliches1979" in s and "cite{{cohen1990" in s, "理论章缺文献归属"
    # 机制型假说：三条，编号与检验顺序一致
    assert s.count("基于以上分析，本文提出：") == 3
    assert "假说1：" in s and "假说2：" in s and "假说3：" in s
    assert "假说2：{key}通过提高{meds}促进企业{outcome}" in s, "假说2 必须是机制型命题"
    # 正反两面
    assert "但合作研发并非没有代价" in s, "主效应节缺反面讨论"
    assert "这一渠道成立有一个前提" in s, "机制节缺成立前提"
    # 识别策略不设假说；不写系数
    assert "H4" not in s, "外生冲击属识别策略，不应在理论章设假说"
    assert "系数为" not in s
    # 写作层指令须体现顶刊范式
    from econlab.writing.writer import SECTION_INSTRUCTIONS

    instr = SECTION_INSTRUCTIONS["理论分析与研究假设"]
    assert "CSSCI 顶刊" in instr and "机制型命题" in instr
    assert "抽象名词堆叠" in instr


def test_theory_heterogeneity_dimensions_follow_top_journal_style():
    """边界条件节按顶刊「从……看」分层，机制落到具体经济行为。

    旧版用「一是X的差别」机械罗列、且只讲抽象条件；顶刊写法是
    「从所有权性质看 / 从地区条件看 / 从企业年龄看」，每条给出方向判断，
    并与实证表 T3 的真实分组维度一一对应。
    """
    s = _src(mg._sec_theory)
    for marker in ("从所有权性质看", "从地区条件看", "从企业年龄看"):
        assert marker in s, f"边界条件节缺顶刊式分层：{marker}"
    assert "因此，{key}在非国有企业中转化为{outcome}的程度可能更高" in s
    assert "因此，{key}对{outcome}的促进作用在中西部地区可能更强" in s
    # 维度来自 t3 真实字段，而非写死
    assert "dims_order" in s and 'c.get("group")' in s


def test_theory_mechanism_is_concrete_and_two_sided():
    """传导机制必须是可观察的动作链，并写明成立前提，不做抽象名词堆叠。"""
    s = _src(mg._sec_theory)
    assert "安排研发人员" in s and "二次开发" in s, "机制缺具体动作"
    assert "若合作仅限签约与名义上的联合署名" in s, "机制缺失效条件"


def test_theory_section_is_assembled_before_data():
    """理论章必须接在文献述评之后、数据与变量之前（与参考范文第三章位置一致）。"""
    import inspect

    src = inspect.getsource(mg.compose_generic)
    theory_at = src.find("_sec_theory(p)")
    lit_at = src.find("_sec_literature(p),")
    data_at = src.find("_sec_data(p),")
    assert lit_at < theory_at < data_at, "理论章的组装位置不对"


def test_empirical_sections_have_fine_grained_architecture():
    """实证各章须有细架构（多个 \\subsection），每节只回答一个问题。

    旧版四章全是 0 子标题，读起来是一长段平铺叙述，内部逻辑不清。
    此测试锁住：基准结果 / 机制检验 / 异质性 / 稳健性 各有 ≥3 个 \\subsection，
    且写作层指令要求保留这些小节标题。
    """
    from econlab.writing.writer import SECTION_INSTRUCTIONS

    for fn in (mg._sec_results, mg._sec_mech, mg._sec_het, mg._sec_robust):
        s = _src(fn)
        n_sub = s.count("subsection{")
        assert n_sub >= 3, f"{fn.__name__} 只有 {n_sub} 个子节，架构过平"

    # 写作层指令必须显式要求保留 subsection，否则改写层会把结构压平
    for key in ("基准结果", "机制检验", "异质性", "稳健性检验"):
        instr = SECTION_INSTRUCTIONS[key]
        assert "subsection" in instr, f"{key} 的改写指令未要求保留小节结构"


def test_mech_statistical_test_section_has_body_text():
    """机制检验的「中介效应的统计检验」小节须有正文说明，不能只有一张表。

    旧版 Sobel/Goodman/Aroian/Bootstrap 的比较只进网页分析卡片，正文里读者
    只看到一张表却没有任何解读；此处锁住四个检验口径必须在正文出现。
    """
    s = _src(mg._sec_mech)
    assert "中介效应的统计检验" in s, "机制检验缺统计检验小节"
    for kw in ("Sobel", "Goodman", "Aroian", "Bootstrap"):
        assert kw in s, f"统计检验说明缺 {kw}"


def test_results_section_separates_magnitude_from_boundary():
    """基准结果须把「经济量级」与「适用边界」分开成节。

    范本第五章的做法是：先报数，再解释量级，最后单独交代识别边界；
    旧版把三者混在同一段，读者分不清哪句是结果、哪句是作者的自我限制。
    """
    s = _src(mg._sec_results)
    for sub in ("模型设定与列的含义", "系数的逐列解读",
                "经济量级与模型解释力", "结果判断与适用边界"):
        assert sub in s, f"基准结果缺小节：{sub}"
    # 量级必须带标准差单位与 R^2 锚点，边界必须带条件独立假设
    assert "个标准差" in s, "经济量级小节缺标准差换算"
    assert "R^2" in s, "经济量级小节缺解释力"
    assert "条件独立假设" in s, "适用边界小节缺识别条件"


def test_literature_review_cites_are_all_in_bibliography():
    r"""文献述评的 \cite 键必须都能在 REFERENCES 的 bibitem 里找到。"""
    import re

    lit = _src(mg._sec_literature)
    refs = mg.REFERENCES
    used = set()
    for c in re.findall(r"\\cite\{\{([^}]*)\}\}", lit):  # f-string 双花括号
        used |= {x.strip() for x in c.split(",")}
    defined = set(re.findall(r"\\bibitem\{([^}]*)\}", refs))
    assert used, "文献述评一条引用都没有"
    assert used <= defined, f"这些引用键没有 bibitem：{sorted(used - defined)}"


def test_literature_review_pairs_author_and_cite_key():
    r"""正文出现的作者年份，必须与 \cite 键的人口/年份一致，不许张冠李戴。"""
    s = _src(mg._sec_literature)
    pairs = {
        "刘斐然等（2023）": "liufairan2023",
        "王靖宇等（2023）": "wang2023",
        "Griliches（1979）": "griliches1979",
        "刘岩等（2015）": "liuyan2015",
        "李雪松等（2022）": "lixuesong2022",
        "孔东民等（2017）": "kong2017",
        "周开国等（2017）": "zhou2017",
    }
    for name, key in pairs.items():
        assert name in s, f"正文缺作者归属：{name}"
        assert key in s, f"正文缺对应引用键：{key}"
