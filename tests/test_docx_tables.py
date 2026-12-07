"""Word 版表格必须和 PDF 的 booktabs 三线表长得一样。

回归点：
1. pandoc 从 \\toprule/\\midrule/\\bottomrule 转不出任何边框，Word 里表格
   过去是一片没有线框的文字；
2. 旧版给每个 <w:tbl> 无条件插入 tblPr，而 pandoc 本来就带一个，结果每张表
   有两个 tblPr（非法 Word XML）。现在必须先合并再改。
另外顺手守住「图表」页改名与按论文流程混排不被回退。
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

from econlab.report import docx_export as de

HEADER = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

ROWS = (
    '<w:tr><w:trPr><w:tblHeader w:val="on"/></w:trPr>'
    '<w:tc><w:tcPr /><w:p><w:r><w:t>A</w:t></w:r></w:p></w:tc>'
    '<w:tc><w:tcPr /><w:p><w:r><w:t>B</w:t></w:r></w:p></w:tc></w:tr>'
    '<w:tr><w:tc><w:tcPr /><w:p><w:r><w:t>1</w:t></w:r></w:p></w:tc>'
    '<w:tc><w:tcPr /><w:p><w:r><w:t>2</w:t></w:r></w:p></w:tc></w:tr>'
)
GRID = '<w:tblGrid><w:gridCol w:w="1000"/><w:gridCol w:w="1000"/></w:tblGrid>'


def _mkdocx(path: Path, tbl: str) -> Path:
    doc = f"{HEADER}<w:document {NS}><w:body>{tbl}</w:body></w:document>"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", doc)
        z.writestr("word/styles.xml", "<w:styles/>")
    return path


def _read(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return z.read("word/document.xml").decode("utf-8")


def test_booktabs_rules_and_center(tmp_path):
    tbl = (
        '<w:tbl><w:tblPr><w:tblStyle w:val="Table"/>'
        '<w:tblW w:type="auto" w:w="0"/><w:tblLook w:val="0020"/></w:tblPr>'
        + GRID + ROWS + "</w:tbl>"
    )
    p = _mkdocx(tmp_path / "a.docx", tbl)
    assert de._style_tables(p) == 1
    x = _read(p)
    assert x.count("<w:tblPr>") == 1
    assert x.count("<w:tblBorders>") == 1
    assert '<w:top w:val="single" w:sz="12"' in x          # 顶线 1.5pt
    assert '<w:bottom w:val="single" w:sz="12"' in x       # 底线 1.5pt
    assert '<w:left w:val="nil"/>' in x and '<w:right w:val="nil"/>' in x
    assert '<w:insideH w:val="nil"/>' in x and '<w:insideV w:val="nil"/>' in x
    assert '<w:jc w:val="center"/>' in x
    # CT_TblPrBase 顺序：jc / tblBorders 必须在 tblLook 之前，否则 Word 忽略整段
    assert x.index("<w:tblBorders>") < x.index("<w:tblLook")
    first, second = re.findall(r"<w:tr(?:\s[^>]*)?>.*?</w:tr>", x, re.S)
    assert first.count("<w:tcBorders>") == 2               # 表头下 0.75pt
    assert '<w:bottom w:val="single" w:sz="6"' in first
    assert "<w:tcBorders>" not in second                   # 正文行不加横线
    assert "word/styles.xml" in zipfile.ZipFile(p).namelist()


def test_merges_duplicate_tblpr(tmp_path):
    tbl = (
        '<w:tbl><w:tblPr><w:jc w:val="center"/></w:tblPr>'
        '<w:tblPr><w:tblStyle w:val="Table"/><w:tblLook w:val="0020"/></w:tblPr>'
        + GRID + ROWS + "</w:tbl>"
    )
    p = _mkdocx(tmp_path / "dup.docx", tbl)
    de._style_tables(p)
    x = _read(p)
    assert x.count("<w:tblPr>") == 1
    assert '<w:tblStyle w:val="Table"/>' in x
    assert '<w:tblLook w:val="0020"/>' in x
    assert x.count('<w:jc w:val="center"/>') == 1
    assert x.count("<w:tblBorders>") == 1


def test_table_without_tblpr_and_idempotent(tmp_path):
    p = _mkdocx(tmp_path / "bare.docx", "<w:tbl>" + GRID + ROWS + "</w:tbl>")
    assert de._style_tables(p) == 1
    once = _read(p)
    assert once.count("<w:tblPr>") == 1
    de._style_tables(p)
    assert _read(p) == once                                 # 幂等


def test_charts_tab_and_paper_order():
    html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(encoding="utf-8")
    assert 'data-pane="tables">图表</button>' in html
    assert 'id="charts"' in html and 'id="charts-meta"' in html
    assert "function sortCharts()" in html
    assert "el.tables" not in html and "el.figures" not in html
    order = re.search(r"const PAPER_ORDER = \[(.*?)\];", html, re.S).group(1)
    ids = re.findall(r'"([^"]+)"', order)
    assert ids.index("T1") < ids.index("T2") < ids.index("T9")
    assert ids.index("T7") < ids.index("F3") < ids.index("F2")
    assert ids.index("F2") < ids.index("T6a") < ids.index("T6s")
    assert ids.index("T6s") < ids.index("T3") < ids.index("T4")
    assert ids[-1] == "F1"
