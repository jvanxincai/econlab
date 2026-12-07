"""快速任务：一句话需求 -> 直接给表和图，不跑论文流水线。

分工刻意切干净：
- 这里（Web 进程）只做三件事：解析数据源、把中文需求翻成任务意图、起子进程；
- ``scripts/quick_task.py``（分析解释器）才碰 pandas，算完写一份 JSON；
- 前端只认 JSON 里的 cards，不再理解业务。

这样 Web 进程仍然不 import pandas，和 ``datasets.py`` 的既有约束一致。
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import datasets, pipeline

ROOT = datasets.ROOT
DEMO = ROOT / "data" / "用户面板示例.csv"
SCRIPT = ROOT / "scripts" / "quick_task.py"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
TIMEOUT = 180
MAX_RUN_SOURCES = 6


class QuickError(Exception):
    """可以直接展示给用户的错误（400）。"""


# ------------------------------------------------------------ 意图解析
# 顺序即优先级：「相关性」要先于「分布」，「描述性统计」要先于「统计」类词。
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # 「逐步加入控制变量」必须排在「相关 / 回归」之前：句子里出现「相关控制变量」
    # 或「基准回归」时，若落到 corr / reg，用户要的多列设定会被静默换成单方程。
    ("stepwise", ("逐步加入", "逐步回归", "逐次加入", "逐个加入", "逐列", "嵌套模型",
                  "层次回归", "分层回归", "基准回归", "逐步", "stepwise", "nested", "hierarchical")),
    ("summary", ("描述性统计", "描述统计", "统计描述", "统计摘要", "汇总", "概况", "数据概览", "基本统计")),
    ("corr", ("相关", "共线")),
    ("trend", ("趋势", "随时间", "逐年", "年度变化", "时间变化", "演变")),
    ("group", ("分组", "组间", "差异", "比较", "对比", "异质性")),
    ("reg", ("回归", "影响", "系数", "显著", "解释力")),
    ("dist", ("分布", "直方图", "histogram", "箱线", "偏态", "离群", "集中")),
)

# 意图回执：把「系统理解成了什么」明确显示给用户，而不是只丢一个结果。
_LABELS = {
    "stepwise": "逐步加入控制变量 · 基准回归",
    "summary": "描述性统计",
    "corr": "相关系数",
    "trend": "时间趋势",
    "group": "分组比较",
    "reg": "简单回归（单方程 OLS）",
    "dist": "变量分布",
}

# 用户顺带提出、但快速任务做不到的要求。不静默忽略：逐条回显，并指明该去哪里做。
_EXTRA_REQUIREMENTS: tuple[tuple[str, str], ...] = (
    ("固定效应", "快速任务不含固定效应；需要个体/年份固定效应请到「新建任务」勾选"),
    ("双向固定", "快速任务不含双向固定效应；请到「新建任务」设定固定效应"),
    ("聚类", "快速任务用 HC1 异方差稳健标准误，未做聚类；聚类层级请在「新建任务」设定"),
    ("工具变量", "快速任务不做 2SLS/工具变量；请到「新建任务」的稳健性里勾选"),
    ("2sls", "快速任务不做 2SLS；请到「新建任务」的稳健性里勾选"),
    ("双重差分", "快速任务不做 DID；请到「新建任务」勾选 DID 分析"),
    ("中介", "快速任务不做中介效应检验；请到「新建任务」勾选机制分析"),
    ("分位数", "快速任务不做分位数回归；请到「新建任务」的稳健性里勾选"),
    ("事件研究", "快速任务不做事件研究；请到「新建任务」勾选 DID 分析"),
    ("安慰剂", "快速任务不做安慰剂检验；请到「新建任务」勾选 DID 分析"),
)


def parse_intent(prompt: str, columns: list[str]) -> dict:
    """把一句中文需求翻成 {task, vars, label, notes}；不依赖数据内容，纯字符串判断。

    ``label`` 是意图回执，``notes`` 列出被识别但快速任务做不到的附加要求。
    这两项都会显示在结果栏，避免「用户要逐步回归、系统给了单方程」这种静默降级。
    """
    text = (prompt or "").strip()
    if not text:
        raise QuickError("请先写下你想对数据做什么")
    low = text.lower()
    task = "summary"
    for name, words in _RULES:
        if any(w.lower() in low for w in words):
            task = name
            break
    notes: list[str] = []
    for needle, msg in _EXTRA_REQUIREMENTS:
        if needle.lower() in low and msg not in notes:
            notes.append(msg)
    # 命中的列名按在句子里出现的先后排序，供脚本判断「A 对 B 的影响」
    hits = []
    for c in columns:
        name = str(c)
        pos = low.find(name.lower())
        if pos >= 0:
            hits.append((pos, name))
    hits.sort()
    seen, ordered = set(), []
    for _, name in hits:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return {"task": task, "vars": ordered, "prompt": text,
            "label": _LABELS[task], "notes": notes}


# ------------------------------------------------------------ 数据源
def _columns(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    sep = "\t" if suffix in {".tsv", ".tab"} else ","
    for enc in ("utf-8-sig", "gbk", "utf-8"):
        try:
            with path.open("r", encoding=enc, newline="") as fh:
                row = next(csv.reader(fh, delimiter=sep), [])
            return [h.strip().lstrip("\ufeff") for h in row if h.strip()]
        except UnicodeDecodeError:
            continue
    return []


def resolve_source(source: str | None) -> tuple[Path, str, list[str]]:
    source = (source or "demo").strip()
    if source == "demo":
        if not DEMO.exists():
            raise QuickError("找不到内置示例数据 data/用户面板示例.csv")
        return DEMO, "内置示例 · 用户面板示例.csv", _columns(DEMO)

    kind, _, ident = source.partition(":")
    if kind == "dataset":
        try:
            meta = datasets.load(ident)
        except Exception:  # noqa: BLE001 - 缺文件/坏 meta 一律当找不到
            raise QuickError("找不到这个上传数据集，请重新上传") from None
        path = Path(meta.get("path") or "")
        if not path.exists():
            raise QuickError("该数据集文件已不在磁盘上，请重新上传")
        cols = [str(c.get("name")) for c in meta.get("columns") or [] if c.get("name")]
        return path, f"已上传 · {meta.get('file') or ident}", cols

    if kind == "run":
        if not re.fullmatch(r"\d{8}-\d{6}", ident):
            raise QuickError("运行编号不合法")
        path = pipeline.RUNS / ident / "data" / "panel.csv"
        if not path.exists():
            raise QuickError("这次运行没有留下整理好的面板数据")
        return path, f"运行 {ident} 的面板数据", _columns(path)

    raise QuickError("未知的数据源")


def sources() -> list[dict]:
    out: list[dict] = []
    if DEMO.exists():
        out.append({"id": "demo", "label": "内置示例 · 用户面板示例.csv", "kind": "demo"})
    for d in datasets.list_all()[:8]:
        out.append({
            "id": f"dataset:{d['dataset_id']}", "label": f"已上传 · {d.get('file') or d['dataset_id']}",
            "kind": "dataset", "n_rows": d.get("n_rows"), "n_cols": d.get("n_cols"),
        })
    if pipeline.RUNS.exists():
        n = 0
        for p in sorted(pipeline.RUNS.iterdir(), reverse=True):
            if not p.is_dir() or not (p / "data" / "panel.csv").exists():
                continue
            out.append({"id": f"run:{p.name}", "label": f"运行 {p.name} 的面板数据", "kind": "run"})
            n += 1
            if n >= MAX_RUN_SOURCES:
                break
    return out


# ------------------------------------------------------------ 执行
def _py() -> str:
    return str(pipeline.ANALYSIS_PY) if pipeline.ANALYSIS_PY.exists() else sys.executable


def _compute(path: Path, intent: dict) -> dict:
    fd, tmp = tempfile.mkstemp(prefix="econlab-quick-", suffix=".json")
    os.close(fd)
    out = Path(tmp)
    try:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1"}
        proc = subprocess.run(
            [_py(), str(SCRIPT), "--path", str(path),
             "--intent", json.dumps(intent, ensure_ascii=False), "--out", str(out)],
            cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
            env=env, creationflags=CREATE_NO_WINDOW, timeout=TIMEOUT,
        )
        if not out.exists() or out.stat().st_size == 0:
            tail = ((proc.stderr or "") + (proc.stdout or "")).strip()[-300:]
            raise QuickError("计算进程没有产出结果：" + (tail or f"exit={proc.returncode}"))
        return json.loads(out.read_text(encoding="utf-8"))
    except subprocess.TimeoutExpired:
        raise QuickError(f"计算超过 {TIMEOUT} 秒，请换更小的数据或更简单的需求") from None
    finally:
        out.unlink(missing_ok=True)


def run(prompt: str, source: str = "demo") -> dict:
    path, label, columns = resolve_source(source)
    intent = parse_intent(prompt, columns)
    started = time.time()
    result = _compute(path, intent)
    if not result.get("ok"):
        raise QuickError(result.get("error") or "计算失败")
    return {
        **result,
        "prompt": prompt.strip(),
        "intent": intent["task"],
        "intent_label": intent["label"],
        "intent_notes": intent["notes"],
        "vars": intent["vars"],
        "source": source or "demo",
        "source_label": label,
        "elapsed": round(time.time() - started, 2),
    }
