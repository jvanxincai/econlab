"""把编译好的 LaTeX 论文再导出一份 Word。

路线是 pandoc（``pypandoc`` 的二进制发行版自带，不需要用户另装）：
``main.tex -> main.docx``。比"另写一套 docx 生成器"可靠——表格、公式、图、
交叉引用都由 pandoc 从同一份 tex 里转，不会出现两份内容各说各话。

两处必须自己补的：
1. **中文字体**：pandoc 的默认模板只设西文字体，中文在 Word 里会掉到默认
   （常见是宋体以外的替代字体，甚至方框）。这里生成一份 reference.docx 并把
   ``docDefaults`` 的 eastAsia 字体改成宋体。
2. **表格版式**：pandoc 从 booktabs 的 ``\\toprule/\\midrule/\\bottomrule``
   转不出任何边框，Word 里表格就是一片没有线框的文字；它也不写 ``w:jc``。
   所以转完之后逐个 ``w:tbl`` 补三线表边框（顶线 1.5pt、表头下线 0.75pt、
   底线 1.5pt，无竖线）并居中，和 PDF 里的 booktabs 外观一致。

历史坑：早期版本对每个 ``<w:tbl>`` 无条件插入一个 ``<w:tblPr>``，而 pandoc
本来就带一个，结果每张表有两个 tblPr（非法 Word XML，Word 会静默丢样式）。
``_style_tables`` 现在先合并再改，且可重复调用（幂等）。
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

CJK_FONT = "宋体"
LATIN_FONT = "Times New Roman"


def _pandoc_path() -> str | None:
    try:
        import pypandoc

        return pypandoc.get_pandoc_path()
    except Exception:
        return None


def _reference_doc(pandoc: str, workdir: Path) -> Path | None:
    """生成并改写 pandoc 默认样式表，让中文用宋体、正文用 Times New Roman。"""
    ref = workdir / "econlab-reference.docx"
    try:
        with open(ref, "wb") as fh:
            subprocess.run(
                [pandoc, "--print-default-data-file", "reference.docx"],
                check=True, stdout=fh, stderr=subprocess.DEVNULL, timeout=120,
            )
    except Exception:
        return None

    try:
        with zipfile.ZipFile(ref) as zin:
            items = {n: zin.read(n) for n in zin.namelist()}
        styles = items.get("word/styles.xml")
        if styles is None:
            return ref
        text = styles.decode("utf-8")

        fonts = (
            f'<w:rFonts w:ascii="{LATIN_FONT}" w:hAnsi="{LATIN_FONT}" '
            f'w:eastAsia="{CJK_FONT}" w:cs="{LATIN_FONT}"/>'
        )
        # docDefaults 里通常是 <w:rPr><w:rFonts .../></w:rPr> 或者干脆没有 rFonts
        if "<w:rPrDefault>" in text:
            def fix_default(match: re.Match) -> str:
                block = match.group(0)
                if "<w:rFonts" in block:
                    return re.sub(r"<w:rFonts[^/]*/>", fonts, block, count=1)
                return block.replace("<w:rPr>", "<w:rPr>" + fonts, 1)

            text = re.sub(r"<w:rPrDefault>.*?</w:rPrDefault>", fix_default, text, flags=re.S)
        items["word/styles.xml"] = text.encode("utf-8")

        with zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as zout:
            for name, data in items.items():
                zout.writestr(name, data)
    except Exception:
        return ref
    return ref


# booktabs 三线表：顶/底 1.5pt（w:sz 以 1/8 pt 计），表头下 0.75pt，其余无线
_TBL_BORDERS = (
    "<w:tblBorders>"
    '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
    '<w:left w:val="nil"/>'
    '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
    '<w:right w:val="nil"/>'
    '<w:insideH w:val="nil"/>'
    '<w:insideV w:val="nil"/>'
    "</w:tblBorders>"
)
_TC_HEAD_RULE = (
    "<w:tcBorders>"
    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
    "</w:tcBorders>"
)
_JC = '<w:jc w:val="center"/>'
_TBLPR_OPEN, _TBLPR_CLOSE = "<w:tblPr>", "</w:tblPr>"


def _style_tables(docx: Path) -> int:
    """补三线表边框 + 居中，返回改动的表格数；可重复调用（幂等）。"""
    with zipfile.ZipFile(docx) as zin:
        items = {n: zin.read(n) for n in zin.namelist()}
    xml = items.get("word/document.xml")
    if xml is None:
        return 0
    text = xml.decode("utf-8")
    original = text

    def fix_tblpr(inner: str) -> str:
        # 先清掉上次可能写过的，保证幂等
        inner = re.sub(r"<w:jc\b[^>]*/>", "", inner)
        inner = re.sub(r"<w:tblBorders>.*?</w:tblBorders>", "", inner, flags=re.S)
        add = _JC + _TBL_BORDERS
        # CT_TblPrBase 要求 jc / tblBorders 排在 tblW 之后、tblLook 之前，
        # 否则 Word 会静默忽略整段 tblPr。
        if "<w:tblLook" in inner:
            inner = inner.replace("<w:tblLook", add + "<w:tblLook", 1)
        else:
            inner += add
        return _TBLPR_OPEN + inner + _TBLPR_CLOSE

    # 1) 合并 <w:tbl> 后连续的多个 tblPr（旧版会重复插入），再补 jc + 边框
    def merge(m: re.Match) -> str:
        blocks = re.findall(r"<w:tblPr>.*?</w:tblPr>", m.group(2), flags=re.S)
        inner = "".join(b[len(_TBLPR_OPEN):-len(_TBLPR_CLOSE)] for b in blocks)
        return m.group(1) + fix_tblpr(inner)

    text = re.sub(r"(<w:tbl>)((?:<w:tblPr>.*?</w:tblPr>)+)", merge, text, flags=re.S)
    # 完全没有 tblPr 的表格：补一个
    text = re.sub(r"<w:tbl>(?!<w:tblPr>)", "<w:tbl>" + fix_tblpr(""), text)

    # 2) 每张表的第一行（表头）加 \midrule 细线
    def header_rule(m: re.Match) -> str:
        tbl = m.group(0)
        row = re.search(r"<w:tr(?:\s[^>]*)?>.*?</w:tr>", tbl, re.S)
        if not row:
            return tbl
        head = row.group(0)
        head = re.sub(r"<w:tcPr\s*/>", "<w:tcPr>" + _TC_HEAD_RULE + "</w:tcPr>", head)

        def tcpr(mm: re.Match) -> str:
            inner = re.sub(r"<w:tcBorders>.*?</w:tcBorders>", "", mm.group(1), flags=re.S)
            if "<w:shd" in inner:
                inner = inner.replace("<w:shd", _TC_HEAD_RULE + "<w:shd", 1)
            else:
                inner += _TC_HEAD_RULE
            return "<w:tcPr>" + inner + "</w:tcPr>"

        head = re.sub(r"<w:tcPr>(.*?)</w:tcPr>", tcpr, head, flags=re.S)
        return tbl[:row.start()] + head + tbl[row.end():]

    text = re.sub(r"<w:tbl>.*?</w:tbl>", header_rule, text, flags=re.S)

    if text == original:
        return 0
    items["word/document.xml"] = text.encode("utf-8")
    with zipfile.ZipFile(docx, "w", zipfile.ZIP_DEFLATED) as zout:
        for name, data in items.items():
            zout.writestr(name, data)
    return text.count("<w:tblBorders>")


def build_docx(paper_dir: Path, tex_name: str = "main.tex", out_name: str = "main.docx") -> tuple[bool, str]:
    """把 paper_dir/tex_name 转成同名 .docx。返回 (是否成功, 说明)。"""
    pandoc = _pandoc_path()
    if not pandoc:
        return False, "未安装 pandoc（pypandoc），Word 版跳过"
    tex = paper_dir / tex_name
    if not tex.exists():
        return False, f"{tex.name} 不存在"
    out = paper_dir / out_name

    workdir = Path(tempfile.mkdtemp(prefix="econlab-docx-"))
    try:
        ref = _reference_doc(pandoc, workdir)
        args = [
            pandoc,
            tex_name,
            "-o", out_name,
            "--from", "latex",
            f"--resource-path={paper_dir}",
        ]
        if ref:
            args.append(f"--reference-doc={ref}")
        proc = subprocess.run(
            args, cwd=str(paper_dir), capture_output=True, text=True, timeout=600,
        )
        if proc.returncode != 0 or not out.exists():
            msg = (proc.stderr or "").strip().splitlines()
            return False, "pandoc 转换失败：" + (msg[-1] if msg else f"exit={proc.returncode}")
        _style_tables(out)
        warn = [ln for ln in (proc.stderr or "").splitlines() if "WARNING" in ln]
        return True, f"{out.stat().st_size // 1024} KB" + (f"（{len(warn)} 条警告）" if warn else "")
    except Exception as exc:  # noqa: BLE001 - 导出失败不该让整篇论文失败
        return False, f"Word 导出异常：{exc}"
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
