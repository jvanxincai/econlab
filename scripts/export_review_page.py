r"""把最新 run 的论文产物渲染成静态评审页（deploy/index.html）。

用途：sites 发布在线预览。内容 = 论文全文（表格/图内联渲染）+ 头部
质量卡片（改写统计、门禁结果、构建摘要）。不依赖任何第三方库。

    .venv-analysis/Scripts/python.exe scripts/export_review_page.py \
        --run runs/20261207-213826 --out ../econlab-review-site
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def render_tabular(tex: str) -> str:
    """tabular（含 threeparttable/tablenotes 包装）→ HTML <table>。"""
    # 表注
    notes = ""
    m = re.search(r"\\begin\{tablenotes\}(.*?)\\end\{tablenotes\}", tex, re.S)
    if m:
        notes = '<tfoot><tr><td colspan="9" class="tnote">%s</td></tr></tfoot>' % _inline(
            m.group(1).replace(r"\item ", "· "))
    m = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", tex, re.S)
    if not m:
        return ""
    body = m.group(1)
    rows = []
    cur: list[str] = []
    for line in body.split(r"\\"):
        line = line.strip()
        if not line:
            continue
        first = line.split("\n")[0].strip()
        if re.match(r"\\(toprule|midrule|bottomrule|addlinespace|cmidrule)", first):
            continue
        cells = [_inline(c.strip()) for c in line.split("&")]
        cur.append("<td>%s</td>" % "</td><td>".join(cells))
        rows.append("<tr>%s</tr>" % cur[-1])
    return '<table class="res">%s<tbody>%s</tbody>%s</table>' % ("\n".join(rows), notes and "", notes)


def render_table_block(btex: str, tables_dir: Path) -> str:
    """完整 table 环境 → caption + tabular。"""
    cap = re.search(r"\\caption\{([^}]*)\}", btex)
    cap_html = f'<div class="tcap">{_inline(cap.group(1))}</div>' if cap else ""
    return cap_html + render_tabular(btex)


def render_figure_block(btex: str) -> str:
    m = re.search(r"\\includegraphics\[[^\]]*\]\{([^}]*)\}", btex)
    cap = re.search(r"\\caption\{((?:[^{}]|\{[^}]*\})*)\}", btex)
    img = f'<img src="{m.group(1)}" alt="figure">' if m else ""
    caph = f'<div class="tcap">{_inline(cap.group(1))}</div>' if cap else ""
    return f'<div class="fig">{img}{caph}</div>'


def render_equation(btex: str) -> str:
    inner = re.sub(r"\\label\{[^}]*\}", "", btex).strip()
    return f'<div class="eq">{_inline(inner)}</div>'


def render_bibliography(btex: str) -> str:
    items = []
    for m in re.finditer(r"\\bibitem\{([^}]*)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", btex, re.S):
        items.append(f'<li id="bib:{m.group(1)}">{_inline(m.group(2).strip())}</li>')
    return "<h2>参考文献</h2><ol class=\"bib\">%s</ol>" % "".join(items)


_MATH_MAP = {
    "***": "<sup>***</sup>", "**": "<sup>**</sup>", "*": "<sup>*</sup>",
    r"\toprule": "", r"\midrule": "", r"\bottomrule": "",
    r"\checkmark": "✓", r"\vspace{0.6em}": "", r"\vspace{1em}": "",
    r"\noindent": "", r"\,": " ", r"\%": "%", r"\&": "&",
    r"\textbf{": "<b>", r"\textit{": "<i>", r"\emph{": "<i>",
}


def _inline(s: str) -> str:
    out = html.escape(s)
    # \num{...} → 数字
    out = re.sub(r"\\num\{([^}]*)\}", r"\1", out)
    # $^{***}$ → 上标（*** / ** / *）
    out = re.sub(r"\$\^\{(\*+)\}\$", r"<sup>\1</sup>", out)
    out = re.sub(r"\$\^(\*+)\$", r"<sup>\1</sup>", out)
    # 数学环境简写 $x$ → x（内容再做符号映射）
    def math_sub(m):
        inner = m.group(1)
        repl = {r"\times": "×", r"\cdot": "·", r"\approx": "≈", r"\leq": "≤", r"\le": "≤",
                r"\geq": "≥", r"\ge": "≥", r"\hat{\beta}": "β̂", r"\beta": "β", "\\lambda": "λ",
                r"\sigma": "σ", r"\delta": "δ", r"\pm": "±", r"\alpha": "α", r"\mu": "μ",
                r"\sqrt": "√", r"\sum": "Σ", r"\varepsilon": "ε", r"\rho": "ρ", "\\log": "log"}
        for k, v in repl.items():
            inner = inner.replace(k, v)
        inner = re.sub(r"\\(?:mathrm|text|mathbf)\{([^}]*)\}", r"\1", inner)
        inner = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", inner)
        return inner
    out = re.sub(r"\$([^$]*)\$", math_sub, out)
    # \cite{a,b} → [a, b]
    out = re.sub(r"\\cite\{([^}]*)\}", r'<a class="cite" href="#bib:\1">[\1]</a>', out)
    # 剩余命令剥壳
    out = re.sub(r"\\(?:ref|eqref)\{([^}]*)\}", r"\1", out)
    out = out.replace(r"\textbf{", "<b>").replace(r"\textit{", "<i>").replace(r"\emph{", "<i>")
    for k, v in _MATH_MAP.items():
        out = out.replace(html.escape(k), v).replace(k, v)
    out = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", out)
    out = re.sub(r"\\[a-zA-Z]+", "", out)
    out = re.sub(r"\{|\}", "", out)
    return out


def tex_to_html(tex: str, tables_dir: Path, figs_dir: Path) -> str:
    tex = tex.split(r"\begin{document}", 1)[1]
    tex = tex.split(r"\end{document}")[0]

    title = re.search(r"\\title\{\\bfseries([^}]*)\}", tex)
    author = re.search(r"\\author\{(.*?)\}\s*\\date", tex, re.S)

    # 摘要
    parts: list[str] = []
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if m:
        abs_html = m.group(1)
        kw = ""
        mkw = re.search(r"\\textbf\{关键词：\}(.*)", abs_html, re.S)
        if mkw:
            kw = f'<div class="kw">关键词：{_inline(mkw.group(1))}</div>'
            abs_html = abs_html[:mkw.start()]
        abs_p = "".join(f"<p>{_inline(p.strip())}</p>" for p in abs_html.split("\n\n") if p.strip())
        parts.append(f"<section class='abstract'>{abs_p}</section>")
        if kw:
            parts.append(kw)

    # 参考文献先抽出
    bib = ""
    mbib = re.search(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", tex, re.S)
    if mbib:
        bib = render_bibliography(mbib.group(0))

    body = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}.*?\\end\{thebibliography\}", "", tex, flags=re.S)
    body = re.sub(r"\\begin\{abstract\}.*?\\end\{abstract\}", "", body, flags=re.S)
    body = re.sub(r"\\maketitle|\\pagestyle\{[^}]*\}|\\setlength\{[^}]*\}\{[^}]*\}|\\vspace\{[^}]*\}", "", body)

    # 切节
    sec_marks = list(re.finditer(r"\\section\*?\{((?:[^{}]|\{[^}]*\})*)\}", body))
    for i, sm in enumerate(sec_marks):
        end = sec_marks[i + 1].start() if i + 1 < len(sec_marks) else len(body)
        seg = body[sm.end():end]
        chunks: list[str] = [f"<h2>{_inline(sm.group(1))}</h2>"]
        # 子节
        sub_marks = list(re.finditer(r"\\subsection\*?\{((?:[^{}]|\{[^}]*\})*)\}", seg))
        pos = 0
        for j, sm2 in enumerate(sub_marks):
            if sm2.start() > pos:
                chunks.extend(_render_flow(seg[pos:sm2.start()], tables_dir))
            chunks.append(f"<h3>{_inline(sm2.group(1))}</h3>")
            pos = sm2.end()
        if pos < len(seg):
            chunks.extend(_render_flow(seg[pos:], tables_dir))
        parts.append("<section>%s</section>" % "".join(chunks))
    parts.append(bib)

    head = ""
    if title:
        head += f"<h1>{_inline(title.group(1).strip())}</h1>"
    if author:
        head += f"<div class='author'>{_inline(author.group(1).replace('\\\\', '<br>'))}</div>"
    return head + "\n".join(parts)


def _render_flow(seg: str, tables_dir: Path) -> list[str]:
    """段落流：表格/图/公式环境 → 专用块；其余按空行分段。"""
    out: list[str] = []
    pat = re.compile(
        r"(\\begin\{table\}(?:\[[^\]]*\])?.*?\\end\{table\}"
        r"|\\begin\{figure\}(?:\[[^\]]*\])?.*?\\end\{figure\}"
        r"|\\begin\{equation\}(?:\[[^\]]*\])?.*?\\end\{equation\}"
        r"|\\begin\{align\}(?:\[[^\]]*\])?.*?\\end\{align\})", re.S)
    pos = 0
    for m in pat.finditer(seg):
        if m.start() > pos:
            out.extend(_paras(seg[pos:m.start()], tables_dir))
        blk = m.group(0)
        if blk.startswith(r"\begin{table}"):
            out.append(render_table_block(blk, tables_dir))
        elif blk.startswith(r"\begin{figure}"):
            out.append(render_figure_block(blk))
        else:
            out.append(render_equation(re.sub(r"\\begin\{(?:equation|align)\}(?:\[[^\]]*\])?", "", blk)
                                       .replace(re.search(r"\\end\{(?:equation|align)\}", blk).group(0), "")))
        pos = m.end()
    if pos < len(seg):
        out.extend(_paras(seg[pos:], tables_dir))
    return out


def _paras(seg: str, tables_dir: Path | None = None) -> list[str]:
    out: list[str] = []
    # \input{tables/X} → 渲染对应表格文件
    pos = 0
    for m in re.finditer(r"\\input\{tables/(\w+)\}", seg):
        if m.start() > pos:
            out.extend(_plain_paras(seg[pos:m.start()]))
        f = tables_dir / f"{m.group(1)}.tex" if tables_dir else None
        if f and f.exists():
            out.append(render_table_block(f.read_text(encoding="utf-8"), tables_dir))
        pos = m.end()
    if pos < len(seg):
        out.extend(_plain_paras(seg[pos:]))
    return out


def _plain_paras(seg: str) -> list[str]:
    return [f"<p>{_inline(p.strip())}</p>" for p in re.split(r"\n\s*\n", seg) if p.strip()]


PAGE_CSS = """
:root { --ink:#1a1d21; --mut:#6b7280; --line:#e5e7eb; --accent:#0f4c81; --bg:#faf9f6; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:15px/1.85 "Source Han Serif SC","Noto Serif SC","SimSun",Georgia,serif; }
.wrap { max-width:900px; margin:0 auto; padding:32px 28px 80px; }
.badges { display:flex; gap:8px; flex-wrap:wrap; margin:0 0 24px; }
.badge { font:600 12px/1 "Source Han Sans SC","Microsoft YaHei",sans-serif; padding:6px 12px;
  border-radius:999px; border:1px solid var(--line); background:#fff; }
.badge.ok { color:#166534; border-color:#bbf7d0; background:#f0fdf4; }
.badge.warn { color:#92400e; border-color:#fde68a; background:#fffbeb; }
h1 { font-size:26px; line-height:1.45; margin:8px 0 6px; }
.author { color:var(--mut); font-size:13px; margin-bottom:26px; }
h2 { font-size:19px; margin:34px 0 12px; padding-left:10px; border-left:4px solid var(--accent); }
h3 { font-size:16px; margin:22px 0 8px; }
p { margin:10px 0; text-align:justify; }
.abstract { background:#fff; border:1px solid var(--line); border-radius:10px; padding:20px 24px; margin-bottom:8px; }
.abstract p { font-size:14px; color:#333; }
.kw { font-size:13px; color:var(--mut); padding:0 24px 18px; background:#fff;
  border:1px solid var(--line); border-top:0; border-radius:0 0 10px 10px; margin:-10px 0 8px; }
table.res { width:100%; border-collapse:collapse; font:12.5px/1.6 "Source Han Sans SC","Microsoft YaHei",sans-serif;
  background:#fff; margin:10px 0 6px; border:1px solid var(--line); }
table.res td { padding:5px 9px; border-bottom:1px solid #f0f0ee; }
table.res tr:first-child td { font-weight:600; background:#f6f5f2; }
table.res .tnote { color:var(--mut); font-size:11.5px; }
.tcap, .fig .tcap { font:600 13px/1.6 "Source Han Sans SC","Microsoft YaHei",sans-serif; margin:18px 0 4px; }
.fig { text-align:center; margin:16px 0; }
.fig img { max-width:100%; border:1px solid var(--line); border-radius:8px; background:#fff; }
.eq { text-align:center; font-family:Georgia,serif; margin:14px 0; }
.cite { color:var(--accent); text-decoration:none; font-size:0.85em; }
ol.bib { font-size:13px; color:#374151; line-height:1.8; }
ol.bib li { margin-bottom:6px; }
"""


def build_cards(run_dir: Path, paper_dir: Path) -> str:
    badges = []
    q = {}
    try:
        q = json.loads((paper_dir / "quality_report.json").read_text(encoding="utf-8"))
    except Exception:
        pass
    ok = q.get("ok") and q.get("counts", {}).get("high", 0) == 0
    badges.append(('<span class="badge ok">质量门禁 PASS · high=0</span>' if ok
                   else '<span class="badge warn">质量门禁 FAIL</span>'))
    try:
        j = json.loads((paper_dir / "revision_journal.json").read_text(encoding="utf-8"))
        n = len(j.get("revisions", []))
        k = sum(1 for r in j.get("revisions", []) if r.get("changed"))
        badges.append(f'<span class="badge ok">LLM 改写 {k}/{n} 节保真通过</span>')
        badges.append(f'<span class="badge">{html.escape(j.get("model", ""))}</span>')
    except Exception:
        pass
    bad = q.get("checks", {})
    if bad:
        names = {"placeholder": "占位符", "numbers": "数字保真", "citations": "引用保真",
                 "claim_strength": "断言强度", "style": "文风", "demo_banner": "演示声明"}
        passed = "·".join(f"{v}{'✓' if bad.get(k) else '✗'}" for k, v in names.items() if k in bad)
        badges.append(f'<span class="badge">{html.escape(passed)}</span>')
    return '<div class="badges">%s</div>' % "".join(badges)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "runs" / "20261207-213826"))
    ap.add_argument("--paper", default="paper_v2")
    ap.add_argument("--out", default=str(ROOT.parent / "econlab-review-site"))
    a = ap.parse_args()
    run = Path(a.run)
    paper = run / a.paper
    tex = (paper / "main.tex").read_text(encoding="utf-8")
    body = tex_to_html(tex, paper / "tables", paper / "figures")
    cards = build_cards(run, paper)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figs = out / "figures"
    if figs.exists():
        shutil.rmtree(figs)
    if (paper / "figures").exists():
        shutil.copytree(paper / "figures", figs, ignore=shutil.ignore_patterns("*.txt"))
    (out / "index.html").write_text(
        f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>econlab 论文评审 · {html.escape(run.name)}</title>
<style>{PAGE_CSS}</style></head><body><div class="wrap">
{cards}
{body}
<footer style="margin-top:48px;color:#9ca3af;font-size:12px">
econlab 自动实证研究管线 · run {html.escape(run.name)} · 论文由确定性模板生成，叙述文字经 LLM 按保真门禁改写</footer>
</div></body></html>""",
        encoding="utf-8")
    print(f"ok -> {out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
