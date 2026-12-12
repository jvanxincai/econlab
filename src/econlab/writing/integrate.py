r"""把写作层接入真实论文产物：切章节 → 占位符保护表格 → LLM 改写叙述 → 还原 → 门禁。

在 build_paper.py 里，compose 生成 main.tex 之后、LaTeX 编译之前调用 enhance()。

切分策略：
- 摘要：\begin{abstract} ... \end{abstract} 之间的内容；
- 正文：按 \section{...} 切块。节内的表格/公式/图/itemize/verbatim 等"结构块"
  先替换为 [[KEEPn]] 占位标记，只把叙述文字交给 LLM 改写——这样含表格的
  结果章节（基准结果/机制/异质性/稳健性/DID）也能获得高质量的数字解读，
  而结构块原样还原，交叉引用不被破坏。
- 改写后做数字 + LaTeX 命令 + 占位符顺序 + 变量名 + 断言强度保真比对
  （writer 内完成），不通过就回退原文。

失败/无密钥时：返回 unchanged，原模板论文照常构建，不阻塞。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .guard import guard, write_report
from .writer import writable_section, make_writer

# 结构块：整块保护，不参与改写。注意 \begin{figure}[htbp] 带可选参数。
_BLOCK_RE = re.compile(
    r"(\\input\{[^}]*\}"
    r"|\\begin\{figure\}(?:\[[^\]]*\])?.*?\\end\{figure\}"
    r"|\\begin\{table\}(?:\[[^\]]*\])?.*?\\end\{table\}"
    r"|\\begin\{equation\}(?:\[[^\]]*\])?.*?\\end\{equation\}"
    r"|\\begin\{align\}(?:\[[^\]]*\])?.*?\\end\{align\}"
    r"|\\begin\{verbatim\}.*?\\end\{verbatim\}"
    r"|\\begin\{itemize\}.*?\\end\{itemize\}"
    r"|\\begin\{tabular\}(?:\[[^\]]*\])?.*?\\end\{tabular\}"
    r"|\\begin\{thebibliography\}.*?\\end\{thebibliography\})",
    re.S,
)


# 结构骨架行：标题与文档级命令，整行保护，绝不交给 LLM 改写。
# 教训：只保护 \section 不够——节内的 \subsection{样本}、\subsection{描述性统计}
# 这类小节标题，以及属于上一节末尾的 \appendix，都会被模型当成噪音改掉或删掉，
# 论文的规范骨架（章节层级、附录编号）因此被破坏。
_STRUCT_LINE_RE = re.compile(
    r"^[ \t]*\\(?:subsection|subsubsection|paragraph|appendix"
    r"|newpage|clearpage|tableofcontents)\b[^\n]*$",
    re.M,
)

# 未被 _BLOCK_RE 整块覆盖的环境起止行（如 description/quote/center/minipage）。
_ENV_LINE_RE = re.compile(
    r"^[ \t]*\\(?:begin|end)\{(?!(?:figure|table|equation|align|verbatim"
    r"|itemize|tabular|thebibliography)\})[a-zA-Z*]+\}[^\n]*$",
    re.M,
)


def split_sections(tex: str) -> dict[str, tuple[int, int]]:
    r"""返回 {节名: (start, end)}，end 是下一节 \section 起点或文末。

    紧随 ``\section{...}`` 的 ``\label{...}`` 属于标题而非正文，必须排除在
    改写范围之外——否则它会孤零零落在下一节开头，模型会当成噪音删掉，
    触发"锚点 \label 被删减"回退。
    """
    marks = list(re.finditer(r"\\section\{([^}]*)\}", tex))
    out: dict[str, tuple[int, int]] = {}
    for i, m in enumerate(marks):
        start = m.end()  # 从 \section{X} 之后开始（保留节标题本身不动）
        # 跳过紧随其后的 \label{...}（节标签属于标题骨架）
        lm = re.match(r"\s*\\label\{[^}]*\}", tex[start:])
        if lm:
            start += lm.end()
        end = marks[i + 1].start() if i + 1 < len(marks) else len(tex)
        out[m.group(1)] = (start, end)
    return out


def split_abstract(tex: str) -> tuple[int, int] | None:
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    return (m.start(1), m.end(1)) if m else None


def mask_blocks(text: str) -> tuple[str, list[str]]:
    r"""把结构块替换为 [[KEEPn]] 占位标记，返回 (标记后文本, [原块])。

    只 mask 整块（表格/公式/图等）；\label/\ref/\cite 等**行内结构命令保留在
    原文中**——实测它们被 mask 成行内占位符后，模型改写时更容易把标记当噪音
    删掉（引发"占位标记丢失"回退），而保留可见的命令时保真率更高。
    行内命令的丢失/凭空引用由 writer 的集合语义校验兜底。

    除整块外，**标题骨架行**（\subsection、\appendix 等）也整行 mask：
    标题属于论文规范而非可改写的散文，模型一旦看到就会"顺手优化"，
    把「样本」改成「公式」、把 \appendix 删掉。
    """
    blocks: list[str] = []

    def _sub(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"\n\n[[KEEP{len(blocks) - 1}]]\n\n"

    masked = _BLOCK_RE.sub(_sub, text)
    # 标题与环境行：整行替换成占位符（不含首尾换行，保持行结构）
    def _line_sub(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"[[KEEP{len(blocks) - 1}]]"

    masked = _STRUCT_LINE_RE.sub(_line_sub, masked)
    masked = _ENV_LINE_RE.sub(_line_sub, masked)
    # 按占位符在文本中的实际出现顺序重新编号，使「编号顺序 == 文本顺序」。
    # 否则模型看到 KEEP0,KEEP1,KEEP3,KEEP4,KEEP2 这种乱序编号，
    # 很容易在改写时误判顺序而触发不必要的"占位标记"回退。
    ordered: list[str] = []

    def _renum(m: re.Match) -> str:
        ordered.append(blocks[int(m.group(1))])
        return f"[[KEEP{len(ordered) - 1}]]"

    masked = re.sub(r"\[\[KEEP(\d+)\]\]", _renum, masked)
    return masked, ordered


def unmask_blocks(text: str, blocks: list[str]) -> str:
    """按出现顺序把 [[KEEPn]] 还原为原结构块。"""
    for i, block in enumerate(blocks):
        # 只替换第一个未处理的该标记（占位符在改写稿中应恰好出现一次且有序）
        text = text.replace(f"[[KEEP{i}]]", block, 1)
    return text


def clean_empty_refs(text: str) -> str:
    """删除模型生成的空引用括号，如「（表号见 ）」「（计算依据见 ）」。"""
    return re.sub(r"（[^）]{0,12}见\s*）", "", text)


def move_keywords_to_end(text: str) -> str:
    r"""把摘要里的关键词块确定性移到摘要末尾。

    LLM 改写时经常把代表关键词的 [[KEEPn]] 放到段落中间，导致关键词夹在正文里。
    与其让整节回退到 AI 味浓的模板原文，不如在还原占位块后直接把关键词块归位。
    """
    m = re.search(r"\\vspace\{[^}]*\}\s*\n\s*\\noindent\\textbf\{关键词：\}[^\n]*", text)
    if not m:
        return text
    block = m.group().strip()
    # 若关键词本就在末尾，无需改动
    if not text[m.end():].strip():
        return text
    # 从原位置移除，追加到末尾
    out = (text[:m.start()] + text[m.end():]).rstrip()
    return out + "\n\n" + block + "\n"


def dedupe_itemize_significance(text: str) -> str:
    r"""去掉同一 \item 内重复的显著性套话，只保留首次出现。

    模板原文常在一条里既写「0.250***」又在末尾写「在 1% 的水平上显著」两次，
    读起来像机器清单。删除重复尾句不触碰任何数字或星号。
    """
    sig = "在 1\\% 的水平上显著"

    def fix_line(line: str) -> str:
        if not line.lstrip().startswith("\\item"):
            return line
        # 只处理行尾的重复；正文中首次出现（如括号里的解释）保留
        count = line.count(sig)
        if count <= 1:
            return line
        head, tail = line.rsplit(sig, 1)
        # 尾句若只是重复（后面仅剩标点/空白），删除它
        if not tail.strip(" ，。；;、 "):
            return head.rstrip(" ，。；;、 ") + "。"
        return line

    return "\n".join(fix_line(line) for line in text.splitlines())


def strip_formulaic_openers(text: str) -> str:
    r"""删掉句首的公式化过渡前缀：「综上，」「综上所述，」「由此可见，」等。

    这些词不承载任何信息，只是把结论前的铺垫句连成模板腔。删掉之后
    句子依然完整（「综上，基准结论对…是稳健的」→「基准结论对…是稳健的」），
    因此可以在确定性层安全清理，不依赖模型是否听话——实测两遍 LLM 改写
    都可能把模板原文的「综上，」原样留着。
    """
    openers = (
        "综上所述，", "综上，", "总的来说，", "总而言之，", "由此可见，",
        "总体而言，", "值得注意的是，", "需要指出的是，", "需要强调的是，",
    )
    out = []
    for line in text.splitlines():
        stripped = line.lstrip()
        indent = line[: len(line) - len(stripped)]
        for opener in openers:
            if stripped.startswith(opener):
                stripped = stripped[len(opener):]
                break
        out.append(indent + stripped)
    return "\n".join(out)


def escape_bare_percent(text: str) -> str:
    r"""把叙述文字里的裸 ``%`` 转成 ``\%``，避免 LaTeX 把后半句当注释。

    以 ``%`` 开头的整行是作者有意写的 LaTeX 注释，保持原样；
    已经转义的 ``\%`` 不动。
    """
    out: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            out.append(line)
            continue
        out.append(re.sub(r"(?<!\\)%", r"\\%", line))
    return "\n".join(out)


def strip_puffery(text: str) -> str:
    r"""确定性降噪：把空泛形容词换成中性表述，不改数字、事实或论证结构。

    摘要是最常因"新增无依据数字"被整节回退的章节；回退后初稿里的
    「重要经验问题」「系统考察」等空话会留在成稿里。这里在整合层做
    一层词级兜底，只做同义降调，不增删任何经验内容。
    """
    pairs = (
        ("重要经验问题", "研究问题"),
        ("系统考察", "考察"),
        ("全面考察", "考察"),
        ("影响创新质量的重要渠道", "影响创新质量的渠道"),
        ("重要的传导渠道", "传导渠道"),
    )
    for old, new in pairs:
        text = text.replace(old, new)
    return text


def drop_undefined_cites(tex: str) -> str:
    r"""删除没有对应 ``\bibitem`` 的引用键，避免 PDF 里出现 ``[?]``。

    初稿模板偶尔会带上 bibliography 中不存在的键（如 ``\cite{chen2018}``）。
    writer 的门禁只能保证改写不**新增**键，无法判断初稿的键是否真实存在；
    因此在整合层做一次确定性清洗：合法键 = 全文 ``\bibitem`` 集合，
    逐个剔除 ``\cite`` 中的非法键；若该 ``\cite`` 被清空则连同命令一起删掉。
    不改动任何正文数字、LaTeX 结构或其他引用。
    """
    defined = set(re.findall(r"\\bibitem\{([^}]*)\}", tex))
    if not defined:
        return tex

    def clean(m: re.Match[str]) -> str:
        keys = [k.strip() for k in m.group(1).split(",")]
        kept = [k for k in keys if k and k in defined]
        if not kept:
            # 返回空串：正则里可选的前导空格一并吞掉，避免留下「成立 。」
            return ""
        return r"\cite{" + ",".join(kept) + "}"

    return re.sub(r" ?\\cite\{([^}]*)\}", clean, tex)


def enhance(
    main_path: str | Path,
    *,
    results_dir: str | Path,
    study: Any,
    plan: dict[str, Any] | None = None,
    enabled: bool = True,
) -> dict:
    """就地改写 main.tex，并写 quality_report.json / revision_journal.json。

    返回 {"used_llm": bool, "changed": int, "guard": {...}}。
    """
    path = Path(main_path)
    plan = plan or {}
    tex = path.read_text(encoding="utf-8")

    # 先把摘要 + 可改写的正文节切成片段（writable_section 决定哪些节值得改）
    spans: dict[str, tuple[int, int]] = {}
    abs_span = split_abstract(tex)
    if abs_span:
        spans["摘要"] = abs_span
    for label, (s, e) in split_sections(tex).items():
        if writable_section(label) and not any(
                u in tex[s:e] for u in ("\\begin{thebibliography}", "\\begin{verbatim}")):
            spans[label] = (s, e)

    writer = make_writer(enabled=enabled)
    used_llm = False
    changed = 0
    revisions: list[dict] = []
    if writer and spans:
        # 节内结构块先打占位标记，只把叙述文字交给 LLM；
        # 结构块内容（表格系数/公式/图注）作为只读参考附在 %%REF%% 之后，
        # 让模型能引用表内数字做解读，而占位机制保证输出不破坏结构。
        masked: dict[str, str] = {}
        blocks_map: dict[str, list[str]] = {}
        for label, (s, e) in spans.items():
            m, blocks = mask_blocks(tex[s:e].strip())
            if label == "摘要":
                # 关键词段（\vspace 之后）纯排版结构，不参与改写
                idx = m.find("\\vspace")
                if idx != -1:
                    blocks.append(m[idx:])
                    m = m[:idx] + f"\n\n[[KEEP{len(blocks) - 1}]]\n\n"
            ref_parts: list[str] = []
            for b in blocks:
                mt = re.match(r"\\input\{tables/(\w+)\}", b.strip())
                f = path.parent / "tables" / f"{mt.group(1)}.tex" if mt else None
                if f is not None and f.exists():
                    ref_parts.append(f.read_text(encoding="utf-8"))
                else:
                    ref_parts.append(b)
            masked[label] = m + "%%REF%%" + "\n\n%%SEP%%\n\n".join(ref_parts)
            blocks_map[label] = blocks
        # 全文合法标签宇宙 = main.tex 全部 \label + 各附表文件里的 \label
        all_labels = set(re.findall(r"\\label\{([^}]*)\}", tex))
        for f in (path.parent / "tables").glob("*.tex"):
            all_labels |= set(re.findall(r"\\label\{([^}]*)\}", f.read_text(encoding="utf-8")))
        result = writer(masked, study, plan, all_labels=all_labels)
        used_llm = result.used_llm
        revisions = result.journal()
        new_bibitems: dict[str, str] = getattr(result, "new_bibitems", {}) or {}
        # 从后往前替换，避免 offset 漂移
        pairs = [(label, spans[label], result.sections[label]) for label in result.sections
                 if label in spans]
        for label, (s, e), new_text in sorted(pairs, key=lambda x: -x[1][0]):
            restored = unmask_blocks(new_text, blocks_map[label])
            # 摘要：把被 LLM 挪到段落中间的关键词块确定性归位到末尾
            if label == "摘要":
                restored = move_keywords_to_end(restored)
            # 双保险：即使 writer 的保真校验漏掉凭空插入的占位符，也不能把它写进论文。
            if re.search(r"\[\[KEEP\d+\]\]", restored):
                print(f"[writing] {label} 改写稿残留 [[KEEPn]]，跳过本节改写")
                continue
            # 直角引号统一为中文弯引号，与模板体例一致
            restored = restored.replace("「", "“").replace("」", "”")
            tex = tex[:s] + "\n" + restored + "\n" + tex[e:]
            changed += 1
    # 写作层 search_literature 工具检索、且正文实际引用的新文献补进 thebibliography。
    # 必须在 drop_undefined_cites 之前做，否则新 cite 会被当成悬空键删除。
    if new_bibitems and r"\end{thebibliography}" in tex:
        existing_keys = set(re.findall(r"\\bibitem\{([^}]+)\}", tex))
        additions = [b for k, b in new_bibitems.items() if k not in existing_keys]
        if additions:
            tex = tex.replace(
                r"\end{thebibliography}",
                "\n".join(additions) + "\n" + r"\end{thebibliography}",
                1,
            )
    # 裸 % 会把同一行后面的正文变成 LaTeX 注释；无论是否用 LLM 都要转义
    # 无 bibitem 的 \cite 会让 PDF 出现 [?]，确定性剔除（初稿模板也可能带坏键）
    tex = drop_undefined_cites(strip_puffery(strip_formulaic_openers(
        dedupe_itemize_significance(clean_empty_refs(escape_bare_percent(tex)))
    )))
    path.write_text(tex, encoding="utf-8")

    # 门禁：无论是否用 LLM 都跑，确保确定性模板本身也干净
    literature = ""
    for label, (s, e) in split_sections(tex).items():
        if "文献" in label:
            literature = tex[s:e]
            break
    report = guard(tex, results_dir, study, plan, literature_tex=literature)
    write_report(report, path.parent)
    (path.parent / "revision_journal.json").write_text(
        json.dumps({"used_llm": used_llm, "model": getattr(writer, "model", ""),
                    "revisions": revisions}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {"used_llm": used_llm, "changed": changed, "guard": report}
