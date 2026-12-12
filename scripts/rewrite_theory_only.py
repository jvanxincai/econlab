"""只改写「理论分析与研究假设」一节，合入现有 run 的 main.tex 并重新编译。

设计目的：完整 build_paper 会改写全部 13 节。若仅需补救单节（如理论章因
小模型随机性未通过保真而保留原稿），本脚本只调用一次写作链、只改这一节，
其余章节一字不动，从而把 API 开销压到最低。

用法（在 econlab 根目录）：
    PYTHONPATH=src .venv/Scripts/python.exe -u scripts/rewrite_theory_only.py

密钥来自 gitignore 忽略的 .env.local，不写入任何入库文件。
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.local_config import load_local_env  # noqa: E402

load_local_env()

from econlab.report.compile import compile_paper  # noqa: E402
from econlab.report.manuscript_generic import Study  # noqa: E402
from econlab.writing.integrate import (  # noqa: E402
    mask_blocks,
    split_sections,
    unmask_blocks,
)
from econlab.writing.writer import make_writer  # noqa: E402

RUN = ROOT / "runs/20261212-234500"
PAPER = RUN / "paper"
TEX = PAPER / "main.tex"
TARGET = "理论分析与研究假设"

tex = TEX.read_text(encoding="utf-8")
span = split_sections(tex)[TARGET]
start, end = span
raw = tex[start:end].strip()
masked, blocks = mask_blocks(raw)

# 与 enhance.py 一致：结构块内容作为只读参考附在 %%REF%% 之后
ref_parts: list[str] = []
for block in blocks:
    mt = re.match(r"\\input\{tables/(\w+)\}", block.strip())
    table = PAPER / "tables" / f"{mt.group(1)}.tex" if mt else None
    ref_parts.append(table.read_text(encoding="utf-8") if table and table.exists() else block)
masked_full = masked + "%%REF%%" + "\n\n%%SEP%%\n\n".join(ref_parts)

study = Study(**json.loads((RUN / "study.json").read_text(encoding="utf-8")))
writer = make_writer(enabled=True)
if writer is None:
    raise SystemExit("[ABORT] 未加载到 LLM key，writer 不可用")

result = writer({TARGET: masked_full}, study, {})
rev = result.revisions[0]
print(f"[writer] changed={rev.changed} {rev.chars_before}->{rev.chars_after} note={rev.note}")

# 首轮稿必须真正改写、且占位标记与初稿逐一对应
expected = re.findall(r"\[\[KEEP\d+\]\]", masked)
got = re.findall(r"\[\[KEEP\d+\]\]", rev.text)
if not rev.changed or rev.text == raw or sorted(got) != sorted(expected):
    raise SystemExit("[ABORT] 理论章改写未通过保真/占位校验，不写入 main.tex")

restored = unmask_blocks(rev.text, blocks)
if re.search(r"\[\[KEEP\d+\]\]", restored):
    raise SystemExit("[ABORT] 还原后仍残留占位标记，不写入 main.tex")

new_tex = tex[:start] + "\n" + restored + "\n" + tex[end:]

# 工具检索且正文实际引用的新文献补进参考文献表
if result.new_bibitems and r"\end{thebibliography}" in new_tex:
    existing = set(re.findall(r"\\bibitem\{([^}]+)\}", new_tex))
    additions = [b for k, b in result.new_bibitems.items() if k not in existing]
    if additions:
        new_tex = new_tex.replace(
            r"\end{thebibliography}",
            "\n".join(additions) + "\n" + r"\end{thebibliography}",
            1,
        )
        print(f"[bib] 新增 {len(additions)} 条工具检索文献")

TEX.write_text(new_tex, encoding="utf-8")
print(f"[write] 理论章已合入：{len(raw)} -> {len(restored)} 字符")

comp = compile_paper(PAPER)
print(f"[compile] exit={comp.exit_code} pages={comp.pages} errors={len(comp.errors)}")
for err in comp.errors[:5]:
    print("  !", err)
if comp.exit_code != 0 or comp.errors:
    raise SystemExit("[ABORT] 编译未通过")
