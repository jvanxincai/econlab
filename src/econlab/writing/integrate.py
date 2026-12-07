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


def split_sections(tex: str) -> dict[str, tuple[int, int]]:
    r"""返回 {节名: (start, end)}，end 是下一节 \section 起点或文末。"""
    marks = list(re.finditer(r"\\section\{([^}]*)\}", tex))
    out: dict[str, tuple[int, int]] = {}
    for i, m in enumerate(marks):
        start = m.end()  # 从 \section{X} 之后开始（保留节标题本身不动）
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
    """
    blocks: list[str] = []

    def _sub(m: re.Match) -> str:
        blocks.append(m.group(0))
        return f"\n\n[[KEEP{len(blocks) - 1}]]\n\n"

    return _BLOCK_RE.sub(_sub, text), blocks


def unmask_blocks(text: str, blocks: list[str]) -> str:
    """按出现顺序把 [[KEEPn]] 还原为原结构块。"""
    for i, block in enumerate(blocks):
        # 只替换第一个未处理的该标记（占位符在改写稿中应恰好出现一次且有序）
        text = text.replace(f"[[KEEP{i}]]", block, 1)
    return text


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
        # 从后往前替换，避免 offset 漂移
        pairs = [(label, spans[label], result.sections[label]) for label in result.sections
                 if label in spans]
        for label, (s, e), new_text in sorted(pairs, key=lambda x: -x[1][0]):
            restored = unmask_blocks(new_text, blocks_map[label])
            # 直角引号统一为中文弯引号，与模板体例一致
            restored = restored.replace("「", "“").replace("」", "”")
            tex = tex[:s] + "\n" + restored + "\n" + tex[e:]
            changed += 1
        if changed:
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
