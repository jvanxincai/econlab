"""Three-step pipeline that turns the fixture into a compiled paper.

Each step is a real subprocess, not an in-process call, for two reasons: the
estimate step must run under the analysis interpreter (pandas/pyfixest), and a
crash in the analysis environment must not take the web server down with it.

Progress is appended to ``runs/<id>/log.jsonl`` line by line. The HTTP layer only
tails that file, so the SSE stream survives a page reload and multiple viewers
see the same run.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
APP_PY = ROOT / ".venv" / "Scripts" / "python.exe"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def _py(path: Path) -> str:
    return str(path) if path.exists() else sys.executable


@dataclass
class Step:
    id: str
    title: str
    cmd: list[str]
    env: dict[str, str] = field(default_factory=dict)
    timeout_s: int = 900


def load_config(run_dir: Path) -> dict:
    path = run_dir / "config.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


FIGURE_TITLES = {
    "coefplot": "跨设定系数图",
    "placebo": "安慰剂检验系数分布",
    "event_study": "事件研究（动态效应）",
    "binscatter": "分箱散点（变量关系形态）",
    "spec_curve": "规格曲线（设定敏感度）",
}

# F4/F5 是按需生成的「按论证任务选图」：只有真的落盘才进 manifest，
# 缺省不存在，不改变既有运行的图形清单（F1/F2/F3 语义保持不变）。
_OPTIONAL_FIGURES = {"F4": "binscatter", "F5": "spec_curve"}


def _read_json(path: Path) -> dict:
    """读结果 JSON；缺文件或坏 JSON 一律当空，绝不让 manifest 崩掉。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _ci(row: dict) -> dict | None:
    """系数 + 标准误 + 95% 置信区间；缺 CI 时按 coef ± 1.96 se 兜底。"""
    coef = row.get("coef")
    if coef is None:
        return None
    se = row.get("se")
    lo, hi = row.get("ci_lo"), row.get("ci_hi")
    if lo is None or hi is None:
        lo, hi = (coef - 1.96 * se, coef + 1.96 * se) if se is not None else (coef, coef)
    return {"coef": coef, "se": se, "p": row.get("p"), "ci_lo": lo, "ci_hi": hi}


def _k_of(term: str) -> int | None:
    """ES_m3 -> -3，ES_p2 -> 2；与 report/figures.py 的 _k_of 保持一致。"""
    if not term.startswith("ES_"):
        return None
    body = term[3:]
    try:
        return -int(body[1:]) if body.startswith("m") else int(body[1:])
    except ValueError:
        return None


# LaTeX 编译时为每个 \label{tab:ID} 在 main.aux 写入
#   \newlabel{tab:ID}{{编号}{页码}{标题}{...}{}}
# 第二组花括号是 PDF 物理页码。前端「点数字跳到对应表」直接用它定位，
# 比事后解析 PDF 精确、零依赖；罗马数字页码（前置页）不匹配，属预期跳过。
_TABLE_PAGE_RE = re.compile(r"\\newlabel\{tab:([^}]+)\}\{\{[^}]*\}\{([0-9]+)\}")


def _table_pages(paper_dir: Path) -> dict[str, int]:
    """返回 {表号: PDF 页码}，供前端把表格数字定位到论文对应页。

    缺 main.aux（未编译 / 编译中断）时返回空字典，前端据此禁用点击——
    这是降级路径，不应让整个 manifest 失败。
    """
    aux = paper_dir / "main.aux"
    if not aux.exists():
        return {}
    try:
        text = aux.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    return {m.group(1): int(m.group(2)) for m in _TABLE_PAGE_RE.finditer(text)}


def _figure_list(paper_dir: Path, config: dict) -> list[dict]:
    """本次运行真正落盘的图。F1 在 panel / did 两条路径含义不同，按设计判定。"""
    kind = (config.get("design") or {}).get("kind") or "panel"
    types = (
        {"F1": "coefplot", "F2": "placebo", "F3": "event_study"}
        if kind == "panel"
        else {"F1": "event_study", "F2": "placebo"}
    )
    out = []
    for fid, ftype in types.items():
        if (paper_dir / "figures" / f"{fid}.png").exists():
            item = {
                "id": fid, "type": ftype, "title": FIGURE_TITLES[ftype],
                "png": f"paper/figures/{fid}.png",
            }
            # 论文里这张图对应的「分析」由 compose 另存一份纯文本；
            # 有就带上，没有（旧运行目录）就不带，前端按字段缺失处理。
            ana = paper_dir / "figures" / f"{fid}.analysis.txt"
            if ana.exists():
                text = ana.read_text(encoding="utf-8").strip()
                if text:
                    item["analysis"] = text
            out.append(item)
    for fid, ftype in _OPTIONAL_FIGURES.items():
        if (paper_dir / "figures" / f"{fid}.png").exists():
            item = {"id": fid, "type": ftype, "title": FIGURE_TITLES[ftype],
                    "png": f"paper/figures/{fid}.png"}
            ana = paper_dir / "figures" / f"{fid}.analysis.txt"
            if ana.exists() and ana.read_text(encoding="utf-8").strip():
                item["analysis"] = ana.read_text(encoding="utf-8").strip()
            out.append(item)
    return out


def _chart_data(results_dir: Path, config: dict) -> dict:
    """网页交互图的原始数据（纯数据整形：不绘图、不 import matplotlib）。

    刻意重新读原始 ``results/*.json``：``manifest.results`` 为了兼容「结果 JSON」
    标签把 term 裁成 {coef, se, p}，并整份跳过 rows 结构的 F2.json，置信区间与
    安慰剂分布都拿不到。这里只新增字段，不改原有 results 的消费方式。
    """
    plan = _read_json(results_dir / "_plan.json")
    kind = (config.get("design") or {}).get("kind") or "panel"
    term = "key"
    out: dict = {
        "design_kind": kind,
        "labels": {
            "t2": [{"col": x.get("col"), "label": x.get("label")} for x in plan.get("t2") or []],
            "t4": [{"col": x.get("col"), "label": x.get("label"), "kind": x.get("kind")}
                   for x in plan.get("t4") or []],
            "t8_terms": (plan.get("t8") or {}).get("terms") or [],
            "term_labels": plan.get("term_labels") or {},
            "has_did": bool(plan.get("has_did")),
        },
    }

    # 跨设定系数图：列筛选与 manuscript_generic.py 的 coefplot 完全一致
    specs = []
    for prefix, group, items in (("T2", "基准", plan.get("t2") or []),
                                 ("T4", "稳健", plan.get("t4") or [])):
        for item in items:
            if item.get("kind") in {"alt", "replace_key"}:
                continue
            col = item.get("col")
            if not col:
                continue
            spec = f"{prefix}_{col}"
            data = _read_json(results_dir / f"{spec}.json")
            ci = _ci((data.get("terms") or {}).get(term) or {})
            if not ci:
                continue
            specs.append({
                "spec": spec, "col": col, "group": group,
                "label": group + " " + (item.get("label") or col),
                **ci,
            })
    if len(specs) >= 2:
        out["coefplot"] = {
            "term": term,
            "term_label": (plan.get("term_labels") or {}).get(term, term),
            "specs": specs,
        }

    # 事件研究：panel 用 T8、did 用 T4_c2；-1 是省略的基准期，显式补 0
    sources = []
    for spec in (["T8"] if kind == "panel" else ["T4_c2"]):
        data = _read_json(results_dir / f"{spec}.json")
        points = []
        for t, row in (data.get("terms") or {}).items():
            k = _k_of(t)
            if k is None:
                continue
            ci = _ci(row)
            if ci:
                points.append({"k": k, "term": t, "is_base": False, **ci})
        if not points:
            continue
        points.append({"k": -1, "term": None, "is_base": True,
                       "coef": 0.0, "se": 0.0, "p": None, "ci_lo": 0.0, "ci_hi": 0.0})
        points.sort(key=lambda p: p["k"])
        sources.append({
            "spec": spec,
            "policy_year": (plan.get("t8") or {}).get("policy_year"),
            "points": points,
        })
    if sources:
        out["event_study"] = {"sources": sources}

    # 安慰剂分布：F2.json 是 rows 结构，manifest.results 会整份跳过
    f2 = _read_json(results_dir / "F2.json")
    extra = f2.get("extra") or {}
    betas = [r["beta"] for r in (f2.get("rows") or [])
             if isinstance(r, dict) and r.get("beta") is not None]
    if betas:
        out["placebo"] = {
            "betas": betas,
            "real_beta": extra.get("real_beta"),
            "p_value": extra.get("p_value"),
            "reps": extra.get("reps") or (plan.get("f2") or {}).get("reps"),
            "sd_placebo": extra.get("sd_placebo"),
            "mean_placebo": extra.get("mean_placebo"),
        }
    return out


def steps_for(run_dir: Path, config: dict | None = None) -> list[Step]:
    cfg = config if config is not None else load_config(run_dir)
    py = _py(ANALYSIS_PY)
    src = str(ROOT / "src")
    fx = str(ROOT / "fx" / "hdfe_two_way")
    data_dir = run_dir / "data"
    results = str(run_dir / "results")
    paper = str(run_dir / "paper")
    panel = str(data_dir / "panel.csv")
    info = str(data_dir / "panel_info.json")
    truth = str(data_dir / "truth.json")
    common_env = {
        "PYTHONPATH": os.pathsep.join([src, fx]),
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "ECONLAB_PANEL": panel,
    }
    # 写作层 LLM 需要密钥与端点；common_env 是全新字典，不透传父进程环境，
    # 必须显式挑出这些键，否则网页跑时写作层会静默回退到模板。
    for key in ("LLM_API_KEY", "EVAL_LLM_API_KEY", "EVAL_LLM_BASE_URL",
                "EVAL_LLM_MODEL", "EVAL_GEN_MODEL", "EVAL_GEN_TEMPERATURE",
                "ECONLAB_NO_LLM_WRITE"):
        if key in os.environ:
            common_env[key] = os.environ[key]

    mode = cfg.get("mode", "synthetic")
    design = cfg.get("design") or {}
    kind = design.get("kind", "did" if mode == "synthetic" else "did")
    design_path = run_dir / "design.json"
    study_path = run_dir / "study.json"

    # ---- 面板回归：数据 → 逐列估计 → 按设计写作 -------------------------
    if kind == "panel":
        if mode == "upload" and cfg.get("dataset_path"):
            data_step = Step(
                "data",
                "按研究设计整理面板（选列、改名、列表删除）",
                [
                    py,
                    str(ROOT / "scripts/prepare_generic.py"),
                    "--dataset",
                    cfg["dataset_path"],
                    "--design",
                    str(design_path),
                    "--out",
                    panel,
                    "--info",
                    info,
                ],
                common_env,
            )
        else:
            data_step = Step(
                "data",
                "生成内置面板示例（企业—年份，合作研发与创新质量）",
                [py, str(ROOT / "fx/generic_demo/make_data.py")],
                {**common_env, "ECONLAB_DESIGN": str(design_path)},
            )
        return [
            data_step,
            Step(
                "estimate",
                "逐列估计：基准四列 + 机制 + 异质性 + 稳健性 + DID",
                [
                    py,
                    str(ROOT / "scripts/estimate_generic.py"),
                    "--panel",
                    panel,
                    "--info",
                    info,
                    "--out",
                    results,
                    "--design",
                    str(design_path),
                ],
                common_env,
            ),
            Step(
                "compose",
                "结果 → 表格与系数图 → 按设计写作 → PDF",
                [
                    py,
                    str(ROOT / "scripts/build_paper.py"),
                    "--results",
                    results,
                    "--out",
                    paper,
                    "--study",
                    str(study_path),
                    "--design",
                    str(design_path),
                ],
                common_env,
            ),
        ]

    # ---- 双重差分：固定协议的已知真值基准论文 ---------------------------
    if mode == "upload" and cfg.get("dataset_path"):
        mapping_path = run_dir / "mapping.json"
        data_step = Step(
            "data",
            "按列映射整理面板（上传数据）",
            [
                py,
                str(ROOT / "scripts/prepare_panel.py"),
                "--dataset",
                cfg["dataset_path"],
                "--mapping",
                str(mapping_path),
                "--policy-year",
                str(int(cfg.get("policy_year", 2014))),
                "--out",
                panel,
                "--info",
                info,
            ],
            {**common_env, "ECONLAB_TRUTH": truth},
        )
        truth_arg = []
    else:
        data_step = Step(
            "data",
            "生成面板数据（写入真值 truth.json）",
            [py, str(ROOT / "fx/hdfe_two_way/make_data.py")],
            {**common_env, "ECONLAB_TRUTH": truth},
        )
        truth_arg = ["--truth", truth]

    return [
        data_step,
        Step(
            "estimate",
            "逐表估计：7 张回归表 + 置换检验",
            [py, str(ROOT / "fx/hdfe_two_way/estimates/run_all.py")],
            {**common_env, "ECONLAB_RESULT_DIR": results},
        ),
        Step(
            "compose",
            "结果 → 表格 → 图形 → 正文（claim 绑定）",
            [
                py,
                str(ROOT / "scripts/build_paper.py"),
                "--results",
                results,
                "--out",
                paper,
                "--study",
                str(study_path),
                *truth_arg,
            ],
            common_env,
        ),
    ]


class Runner:
    """Runs the pipeline for one run id and streams progress to log.jsonl."""

    def __init__(self, run_id: str, config: dict | None = None, wait: bool = True) -> None:
        self.run_id = run_id
        self.dir = RUNS / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "log.jsonl"
        self._seq = 0
        self._lock = threading.Lock()
        self.status = "pending"
        self.steps: list[dict] = []
        if config is not None:
            (self.dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
            study = config.get("study")
            if study:
                (self.dir / "study.json").write_text(json.dumps(study, ensure_ascii=False, indent=2), encoding="utf-8")
            design = config.get("design")
            if design:
                (self.dir / "design.json").write_text(
                    json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            if config.get("mapping"):
                (self.dir / "mapping.json").write_text(
                    json.dumps(config["mapping"], ensure_ascii=False, indent=2), encoding="utf-8"
                )
        self.config = config if config is not None else load_config(self.dir)

    # -- logging -----------------------------------------------------------
    def log(self, kind: str, **payload) -> dict:
        with self._lock:
            self._seq += 1
            record = {"seq": self._seq, "t": round(time.time(), 3), "kind": kind, **payload}
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    # -- execution ---------------------------------------------------------
    def _stream(self, step: Step) -> bool:
        env = {**os.environ, **step.env}
        proc = subprocess.Popen(
            step.cmd,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            creationflags=CREATE_NO_WINDOW,
            bufsize=1,
        )
        assert proc.stdout is not None
        deadline = time.monotonic() + step.timeout_s
        for line in proc.stdout:
            text = line.rstrip()
            if text:
                self.log("log", step=step.id, text=text)
            if time.monotonic() > deadline:
                proc.kill()
                self.log("log", step=step.id, text=f"[timeout] 超过 {step.timeout_s}s，已终止")
                return False
        return proc.wait() == 0

    def run(self) -> dict:
        self.status = "running"
        steps = steps_for(self.dir, self.config)
        self.log("run.start", run_id=self.run_id, steps=[s.title for s in steps])
        self.log("run.config", mode=self.config.get("mode", "synthetic"), title=(self.config.get("study") or {}).get("title"))

        for step in steps:
            started = time.monotonic()
            self.log("step.start", step=step.id, title=step.title)
            ok = self._stream(step)
            elapsed = round(time.monotonic() - started, 1)
            self.log("step.end", step=step.id, ok=ok, seconds=elapsed)
            self.steps.append({"id": step.id, "title": step.title, "ok": ok, "seconds": elapsed})
            if not ok:
                self.status = "failed"
                self.log("run.failed", step=step.id)
                return self.manifest()

        self.status = "done"
        self.log("run.done", summary=self._summary())
        return self.manifest()

    def _summary(self) -> dict:
        report_path = self.dir / "paper" / "build_report.json"
        if report_path.exists():
            return json.loads(report_path.read_text(encoding="utf-8"))
        return {}

    # -- state -------------------------------------------------------------
    def events(self, after: int = 0) -> list[dict]:
        if not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("seq", 0) > after:
                out.append(rec)
        return out

    def _steps_from_log(self) -> list[dict]:
        """A run loaded from disk has no in-memory steps; the log is the truth."""
        titles: dict[str, str] = {}
        started: dict[str, float] = {}
        out: list[dict] = []
        for rec in self.events(0):
            if rec.get("kind") == "step.start":
                titles[rec["step"]] = rec.get("title", rec["step"])
                started[rec["step"]] = rec.get("t", 0)
            elif rec.get("kind") == "step.end":
                out.append(
                    {
                        "id": rec["step"],
                        "title": titles.get(rec["step"], rec["step"]),
                        "ok": rec.get("ok", False),
                        "seconds": rec.get("seconds"),
                    }
                )
        seen = {s["id"] for s in out}
        for sid, title in titles.items():
            if sid not in seen:
                # 已经开跑但还没结束：不能报 False，否则前端会把正在跑的步骤画成失败
                out.append({"id": sid, "title": title, "ok": None, "seconds": None})
        return out

    def manifest(self) -> dict:
        # 注意：不能把日志重建的结果写回 self.steps。运行中的 manifest 请求会读到
        # 只含 step.start 的半截状态，写回后 run() 再追加，步骤列表就出现重复项。
        steps = self.steps or self._steps_from_log()
        paper_dir = self.dir / "paper"
        tables = []
        for tex in sorted((paper_dir / "tables").glob("*.tex")) if (paper_dir / "tables").exists() else []:
            values = tex.with_suffix(".values.json")
            layout = tex.with_suffix(".layout.json")
            tables.append(
                {
                    "id": tex.stem,
                    "values": json.loads(values.read_text(encoding="utf-8")) if values.exists() else {},
                    "layout": json.loads(layout.read_text(encoding="utf-8")) if layout.exists() else {},
                    "tex": tex.read_text(encoding="utf-8"),
                }
            )
        results_dir = self.dir / "results"
        results = {}
        if results_dir.exists():
            for f in sorted(results_dir.glob("*.json")):
                data = json.loads(f.read_text(encoding="utf-8"))
                if "terms" in data:
                    results[f.stem] = {
                        "n": data.get("n"),
                        "n_clusters": data.get("n_clusters"),
                        "r2_within": round(data["r2_within"], 4) if data.get("r2_within") is not None else None,
                        "formula": (data.get("extra") or {}).get("formula"),
                        "sha": data.get("content_sha256"),
                        "terms": {
                            k: {"coef": v.get("coef"), "se": v.get("se"), "p": v.get("p")}
                            for k, v in data.get("terms", {}).items()
                            if v.get("coef") is not None
                        },
                    }
        # 复现包：PDF / Word / Stata do / 分析面板。前端按这些标记决定显示哪几个下载项，
        # 缺哪个就不显示哪个，避免出现"点了 404"的死链接。
        files = {
            "pdf": paper_dir / "main.pdf",
            "docx": paper_dir / "main.docx",
            "do": self.dir / "analysis.do",
            "csv": self.dir / "data" / "panel.csv",
            "tex": paper_dir / "main.tex",
            "compare": self.dir / "method_compare.pdf",
        }
        downloads = [k for k, f in files.items() if f.exists()]
        config = getattr(self, "config", None) or load_config(self.dir)
        try:
            chart_data = _chart_data(results_dir, config)
        except Exception:
            chart_data = {}  # 交互图数据准备失败不该让整个 manifest 失败
        return {
            "run_id": self.run_id,
            "status": self.status,
            "steps": steps,
            "tables": tables,
            "results": results,
            "summary": self._summary(),
            "has_pdf": files["pdf"].exists(),
            "has_docx": files["docx"].exists(),
            "has_do": files["do"].exists(),
            "has_compare": files["compare"].exists(),
            "downloads": downloads,
            # 网页「表格」页的交互图：只新增字段，原有字段的消费方式一字未动
            "figures": _figure_list(paper_dir, config),
            "chart_data": chart_data,
            # 表号 → PDF 页码：前端点表格数字时跳到论文对应表。缺 aux 时为空。
            "table_pages": _table_pages(paper_dir),
        }


def start_async(run_id: str, config: dict | None = None) -> Runner:
    runner = Runner(run_id, config)
    thread = threading.Thread(target=runner.run, name=f"run-{run_id}", daemon=True)
    thread.start()
    return runner


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def main(argv: Iterable[str] | None = None) -> int:
    """CLI: ``python -m econlab.pipeline`` builds one run synchronously."""
    run_id = new_run_id()
    runner = Runner(run_id)
    runner.run()
    print(json.dumps(runner.manifest()["summary"], ensure_ascii=False, indent=2))
    return 0 if runner.status == "done" else 1


if __name__ == "__main__":
    raise SystemExit(main())
