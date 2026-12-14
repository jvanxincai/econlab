"""数字点击溯源的数据通道：manifest 暴露 table_pages（表号 → PDF 页码）。

页码来自 LaTeX 编译时写入的 paper/main.aux，而非解析 PDF：
  \\newlabel{tab:T2}{{3}{7}{基准回归...}{table.caption.5}{}}
这里 T2 在第 7 页。前端点表格数字时据此跳 #page=7。

关键回归点：
1. 解析要精确（表号与页码对应，不被相似 label 误伤）；
2. 罗马数字页码、损坏行、前言页码不能误配；
3. 缺 main.aux 时降级为空字典，不能让 manifest 崩；
4. 只新增字段，原有 tables / results / downloads 消费方式不变。
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from econlab import pipeline

RUN_ID = "20260101-000000"


def _write(p: Path, obj: dict) -> None:
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def _runner(d: Path) -> pipeline.Runner:
    r = pipeline.Runner.__new__(pipeline.Runner)
    r.run_id = d.name
    r.dir = d
    r.log_path = d / "log.jsonl"
    r._seq = 0
    r._lock = threading.Lock()
    r.status = "done"
    r.steps = []
    r.config = pipeline.load_config(d)
    return r


def _make_run(tmp_path: Path) -> tuple[Path, Path]:
    d = tmp_path / "runs" / RUN_ID
    (d / "results").mkdir(parents=True)
    (d / "paper" / "tables").mkdir(parents=True)
    _write(d / "config.json", {"mode": "synthetic", "design": {"kind": "panel"}})
    _write(d / "paper" / "build_report.json", {"ok": True, "pages": 9})
    (d / "log.jsonl").write_text("", encoding="utf-8")
    return tmp_path / "runs", d


def test_table_pages_parses_labels_exactly(tmp_path):
    _, d = _make_run(tmp_path)
    (d / "paper" / "main.aux").write_text(
        "\\newlabel{tab:T1}{{1}{6}{描述性统计}{table.caption.1}{}}\n"
        "\\newlabel{tab:T2}{{2}{7}{基准回归}{table.caption.2}{}}\n"
        "\\newlabel{tab:T6a}{{7}{13}{机制}{table.caption.3}{}}\n",
        encoding="utf-8",
    )
    assert _runner(d).manifest()["table_pages"] == {"T1": 6, "T2": 7, "T6a": 13}


def test_table_pages_skips_front_matter_and_broken_lines(tmp_path):
    _, d = _make_run(tmp_path)
    (d / "paper" / "main.aux").write_text(
        "\\newlabel{tab:front}{{1}{iv}{前言表}{table.caption.0}{}}\n"  # 罗马页码：跳过
        "\\newlabel{tab:T4}{{10}{18}{稳健性}{table.caption.1}{}}\n"    # 正常：保留
        "\\newlabel{tab:broken}{{}{}{损坏}{}{}}\n"                     # 空页码：跳过
        "some random line with \\newlabel{tab:no_page}{garbage}\n"     # 结构不符：跳过
        "\\newlabel{sec:intro}{{1}{1}{引言}{section.1}{}}\n",          # 非表格 label：跳过
        encoding="utf-8",
    )
    assert _runner(d).manifest()["table_pages"] == {"T4": 18}


def test_table_pages_missing_aux_degrades_to_empty(tmp_path):
    _, d = _make_run(tmp_path)
    # 不写 main.aux：未编译 / 编译中断的降级路径
    m = _runner(d).manifest()
    assert m["table_pages"] == {}
    # 且不能破坏原有字段
    assert isinstance(m["tables"], list)
    assert isinstance(m["results"], dict)
    assert isinstance(m["downloads"], list)


def test_table_pages_is_additive_to_existing_manifest(tmp_path):
    _, d = _make_run(tmp_path)
    (d / "paper" / "main.aux").write_text(
        "\\newlabel{tab:T2}{{1}{7}{基准回归}{table.caption.1}{}}\n", encoding="utf-8"
    )
    _write(d / "results" / "T2_c1.json", {"terms": {"key": {"coef": 0.15, "se": 0.01, "p": 0.0}}})
    m = _runner(d).manifest()
    # 新字段就位
    assert m["table_pages"]["T2"] == 7
    # 旧字段仍是原样：results 是裁剪后的 {coef,se,p}
    assert set(m["results"]["T2_c1"]["terms"]["key"]) == {"coef", "se", "p"}
