"""FastAPI surface: one page, one POST to build a paper, one SSE stream to watch it.

The server holds no run state of its own beyond a dictionary of runners; the
truth lives in ``runs/<id>/log.jsonl`` and the artefacts on disk. That is what
makes a reload mid-run harmless.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from .. import asr, datasets, orchestrator, pipeline, quick
from ..api import literature_api
from ..brief import parse_brief
from ..design import Design

ROOT = Path(__file__).resolve().parents[3]
WEB = ROOT / "web" / "index.html"

app = FastAPI(title="econlab", version="0.2.0", docs_url="/api/docs")
_RUNNERS: dict[str, pipeline.Runner] = {}


def _runner(run_id: str) -> pipeline.Runner:
    if run_id in _RUNNERS:
        return _RUNNERS[run_id]
    if (pipeline.RUNS / run_id).exists():
        runner = pipeline.Runner.__new__(pipeline.Runner)
        runner.run_id = run_id
        runner.dir = pipeline.RUNS / run_id
        runner.log_path = runner.dir / "log.jsonl"
        runner._seq = 0
        runner._lock = __import__("threading").Lock()
        runner.status = "done"
        runner.steps = []
        runner.config = pipeline.load_config(runner.dir)
        _RUNNERS[run_id] = runner
        return runner
    raise HTTPException(404, f"run {run_id} not found")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    if not WEB.exists():
        return HTMLResponse("<h1>web/index.html missing</h1>", status_code=500)
    return HTMLResponse(WEB.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "analysis_python": str(pipeline.ANALYSIS_PY),
        "analysis_python_exists": pipeline.ANALYSIS_PY.exists(),
        "runs_dir": str(pipeline.RUNS),
    }


@app.get("/api/runs")
def list_runs() -> dict:
    runs = []
    if pipeline.RUNS.exists():
        for d in sorted(pipeline.RUNS.iterdir(), reverse=True):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            pdf = d / "paper" / "main.pdf"
            runs.append(
                {
                    "run_id": d.name,
                    "has_pdf": pdf.exists(),
                    "pages": _pages(d),
                }
            )
    return {"runs": runs}


def _pages(run_dir: Path) -> int | None:
    report = run_dir / "paper" / "build_report.json"
    if not report.exists():
        return None
    try:
        return json.loads(report.read_text(encoding="utf-8")).get("pages")
    except json.JSONDecodeError:
        return None


class RunRequest(BaseModel):
    mode: str = "synthetic"
    dataset_id: str | None = None
    mapping: dict | None = None
    study: dict | None = None
    design: dict | None = None


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...)) -> dict:
    blob = await file.read()
    try:
        return datasets.save(file.filename or "data.csv", blob)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


def demo_columns() -> dict:
    """内置面板示例的列画像 + 默认设计。`/api/demo` 与文字解析共用。"""
    base = pipeline.ROOT / "fx" / "generic_demo" / "data"
    info_path = base / "panel_info.json"
    if not info_path.exists():
        return {"available": False, "columns": [], "design": {}}
    info = json.loads(info_path.read_text(encoding="utf-8"))
    r = info["resolved"]
    labels = info["labels"]
    binary = info.get("binary") or {}
    ranges = info.get("ranges") or {}

    design_path = base / "design.json"
    design = json.loads(design_path.read_text(encoding="utf-8")) if design_path.exists() else {}
    if not design:  # 没落盘就退回按 info 重建一份够用的默认值
        design = {
            "kind": "panel",
            "outcome": labels[r["outcome"]],
            "key": [labels[k] for k in r["key"]],
            "controls": [labels[c] for c in r["controls"]],
            "fe": [labels[f] for f in r["fe"]],
            "cluster": labels[r["cluster"]],
        }
    cols = []
    for code, label in labels.items():
        item = {
            "name": label,
            "label": label,
            "code": code,
            "binary": bool(binary.get(code)),
            "n_unique": (ranges.get(code) or {}).get("n"),
            "role": (info.get("roles") or {}).get(code),
        }
        # 低基数列带上取值，供「按东中西部划分」这类多分类解析判断
        values = (ranges.get(code) or {}).get("values")
        if values:
            item["values"] = [str(v) for v in values]
        cols.append(item)
    return {"available": True, "columns": cols, "design": design, "n_obs": info.get("n_obs")}


@app.get("/api/demo")
def demo() -> dict:
    """内置面板示例的变量表与默认设定，供前端在"示例 + 面板回归"下填表。"""
    return demo_columns()


@app.get("/api/datasets")
def list_datasets() -> dict:
    return {"datasets": datasets.list_all()}


@app.post("/api/runs")
def create_run(req: RunRequest | None = None) -> dict:
    run_id = pipeline.new_run_id()
    if (pipeline.RUNS / run_id).exists():
        raise HTTPException(409, "同一秒内重复创建，请稍后再试")

    body = req or RunRequest()
    design = Design.from_dict(body.design)
    config: dict = {"mode": body.mode, "study": body.study or {}, "design": design.to_dict()}

    if body.mode == "upload":
        if not body.dataset_id:
            raise HTTPException(400, "上传数据模式需要 dataset_id")
        try:
            meta = datasets.load(body.dataset_id)
        except KeyError as exc:
            raise HTTPException(404, "找不到该数据集") from exc
        config.update({"dataset_path": meta["path"], "dataset_id": body.dataset_id})
        if design.is_panel:
            problems = design.validate()
            if problems:
                raise HTTPException(400, "研究设计不完整：" + "；".join(problems))
            columns = {c["name"] for c in meta.get("columns") or []}
            # 设计里点到的**所有**列都要核对：中介变量、分组变量、工具变量、
            # 替换指标、DID 的处理组指示列都不在 outcome/key/fe/cluster 里，
            # 只查那四个会让任务跑到估计阶段才因缺列失败。
            missing = [c for c, _ in design.columns() if c not in columns]
            if missing:
                raise HTTPException(400, f"这些列不在数据里：{missing}")
        else:
            mapping = body.mapping or meta.get("guess") or {}
            if not mapping.get("y") or not mapping.get("id") or not mapping.get("year"):
                raise HTTPException(400, "列映射不完整：至少需要结果变量、单位标识与年份")
            if not (mapping.get("treat") or mapping.get("did")):
                raise HTTPException(400, "列映射不完整：需要处理指示列（treat 或 D）")
            config.update({"mapping": mapping, "policy_year": int((body.study or {}).get("policy_year") or 2014)})
    elif design.is_panel:
        problems = design.validate()
        if problems:
            raise HTTPException(400, "研究设计不完整：" + "；".join(problems))

    runner = pipeline.start_async(run_id, config)
    _RUNNERS[run_id] = runner
    return {"run_id": run_id}


class BriefRequest(BaseModel):
    text: str = ""
    source: str = "demo"


@app.post("/api/brief/parse")
def parse_brief_api(req: BriefRequest) -> dict:
    """一句话研究描述 -> 研究设计草稿 + 识别回执。

    只解析、不跑：把结果回填到「新建任务」表单，用户确认后再照常提交。
    列画像来自当前数据源（内置示例 / 上传数据 / 已有 run 的面板）。
    """
    source = req.source or "demo"
    columns: list[dict] = []
    guess: dict = {}
    if source.startswith("dataset:"):
        try:
            meta = datasets.load(source.split(":", 1)[1])
        except KeyError as exc:
            raise HTTPException(404, "找不到该数据集") from exc
        columns = meta.get("columns") or []
        guess = meta.get("guess") or {}
    elif source.startswith("run:"):
        run_id = source.split(":", 1)[1]
        info_path = pipeline.RUNS / run_id / "data" / "panel_info.json"
        if not info_path.exists():
            raise HTTPException(404, "找不到该运行的面板信息")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        labels = info.get("labels") or {}
        # 面板信息里是 自动名 -> 原名，列名按原名还原，与用户看到的表单一致
        columns = [{"name": str(v), "kind": "num"} for v in labels.values()]
    else:
        built = demo_columns()
        columns = built["columns"]
        guess = built["design"]
    result = parse_brief(req.text, columns, guess)
    return {
        **result.to_dict(),
        "source": source,
        "columns": [c.get("name") for c in columns if c.get("name")],
    }


class QuickRequest(BaseModel):
    prompt: str = ""
    source: str = "demo"


@app.get("/api/quick/sources")
def quick_sources() -> dict:
    """快速任务可选的数据源：内置示例、上传数据、已有 run 的面板。"""
    return {"sources": quick.sources()}


@app.get("/api/asr/status")
def asr_status() -> dict:
    """语音输入是否可用：本地 Vosk 中文模型是否已安装。"""
    return asr.status()


@app.post("/api/asr")
async def asr_transcribe(file: UploadFile = File(...)) -> dict:
    """浏览器录好的 16 kHz / 16-bit / 单声道 WAV -> 本地离线转写。

    不调用任何外部服务，音频只在本进程内解码，符合「数据不出本机」。
    """
    data = await file.read()
    if len(data) > 12 * 1024 * 1024:
        raise HTTPException(400, "录音过大（上限 12 MB，约 6 分钟）")
    try:
        text = await run_in_threadpool(asr.transcribe_wav, data)
    except asr.ASRError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"text": text, "local": True}


@app.post("/api/quick")
def quick_run(req: QuickRequest) -> dict:
    """一句话需求 -> 表格与图。不出 PDF / Word / do。"""
    try:
        return quick.run(req.prompt, req.source)
    except quick.QuickError as exc:
        raise HTTPException(400, str(exc)) from exc


class ComponentRequest(BaseModel):
    text: str = ""
    components: list[str] | None = None
    design: dict = {}
    mode: str = "synthetic"
    dataset_id: str | None = None


@app.post("/api/components/plan")
def component_plan(req: ComponentRequest) -> dict:
    """只算执行清单，不跑：给前端在提交前显示"要调动哪些组件"。"""
    try:
        plan = orchestrator.resolve(text=req.text, components=req.components, design=req.design)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return plan.to_dict()


@app.post("/api/components/run")
async def component_run(req: ComponentRequest) -> dict:
    """组件化运行：中枢调度 -> prepare -> estimate(--components) -> 速览。

    同步等待子进程（估计通常几秒），返回结构化表/图/分析文字与执行回执。
    不编译 PDF / Word / do——那是"完整论文"路径的事。
    """
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor

    design = Design.from_dict(req.design)
    try:
        plan = orchestrator.resolve(text=req.text, components=req.components, design=req.design)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not plan.components:
        raise HTTPException(400, "没有可执行的组件")

    # 解析数据源：内置示例 / 上传数据
    dataset_path = None
    if req.mode == "upload":
        if not req.dataset_id:
            raise HTTPException(400, "上传数据模式需要 dataset_id")
        try:
            dataset_path = datasets.load(req.dataset_id)["path"]
        except KeyError as exc:
            raise HTTPException(404, "找不到该数据集") from exc
    problems = design.validate()
    if problems:
        raise HTTPException(400, "研究设计不完整：" + "；".join(problems))

    def _work() -> dict:
        tmp = Path(tempfile.mkdtemp(prefix="econlab-comp-"))
        try:
            design_path = tmp / "design.json"
            design_path.write_text(json.dumps(design.to_dict(), ensure_ascii=False), encoding="utf-8")
            panel, info = tmp / "panel.csv", tmp / "panel_info.json"
            env = {
                **__import__("os").environ,
                "PYTHONPATH": str(ROOT / "src") + __import__("os").pathsep + str(ROOT / "fx" / "hdfe_two_way"),
                "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "1",
            }
            py = pipeline._py(pipeline.ANALYSIS_PY)
            if dataset_path:
                prep = subprocess.run(
                    [py, str(ROOT / "scripts/prepare_generic.py"), "--dataset", dataset_path,
                     "--design", str(design_path), "--out", str(panel), "--info", str(info)],
                    capture_output=True, text=True, env=env, timeout=300,
                )
            else:
                prep = subprocess.run(
                    [py, str(ROOT / "fx/generic_demo/make_data.py")],
                    capture_output=True, text=True,
                    # make_data 用 ECONLAB_PANEL 的父目录当输出目录；指到临时目录，
                    # 免得把示例面板写回 fx/ 污染其他运行。
                    env={**env, "ECONLAB_DESIGN": str(design_path), "ECONLAB_PANEL": str(panel)},
                    timeout=300,
                )
            if prep.returncode != 0:
                raise RuntimeError("数据准备失败：" + (prep.stderr or prep.stdout)[-800:])

            results = tmp / "results"
            results.mkdir(exist_ok=True)
            est = subprocess.run(
                [py, str(ROOT / "scripts/estimate_generic.py"), "--panel", str(panel),
                 "--info", str(info), "--out", str(results), "--design", str(design_path),
                 "--components", ",".join(plan.components)],
                capture_output=True, text=True, env=env, timeout=600,
            )
            if est.returncode != 0:
                raise RuntimeError("估计失败：" + (est.stderr or est.stdout)[-1200:])

            snap_path = tmp / "snapshot.json"
            snap = subprocess.run(
                [pipeline._py(pipeline.APP_PY), str(ROOT / "scripts/build_snapshot.py"),
                 "--results", str(results), "--out", str(snap_path),
                 "--components", ",".join(plan.components)],
                capture_output=True, text=True, env=env, timeout=120,
            )
            if snap.returncode != 0:
                raise RuntimeError("速览生成失败：" + (snap.stderr or snap.stdout)[-800:])
            data = json.loads(snap_path.read_text(encoding="utf-8"))
            data["execution"]["plan"] = plan.to_dict()
            data["estimates_log"] = est.stdout[-2000:]
            return data
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc), "execution": plan.to_dict()}
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    loop = __import__("asyncio").get_running_loop()
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = await loop.run_in_executor(pool, _work)
    if "error" in result:
        raise HTTPException(500, result["error"])
    return result


@app.get("/api/runs/{run_id}/manifest")
def manifest(run_id: str) -> JSONResponse:
    return JSONResponse(_runner(run_id).manifest())


@app.get("/api/runs/{run_id}/events")
async def events(run_id: str, after: int = 0) -> StreamingResponse:
    runner = _runner(run_id)

    async def stream():
        offset = after
        idle = 0
        while True:
            batch = runner.events(offset)
            if batch:
                idle = 0
                for rec in batch:
                    offset = max(offset, rec.get("seq", 0))
                    yield f"data: {json.dumps(rec, ensure_ascii=False)}\n\n"
            else:
                idle += 1
                if runner.status in {"done", "failed"} and idle > 8:
                    yield 'data: {"kind":"stream.end"}\n\n'
                    return
            await asyncio.sleep(0.25)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/runs/{run_id}/paper.pdf")
def paper(run_id: str, download: int = 0) -> FileResponse:
    """内联预览，只有显式点了「下载」才当附件发。

    FileResponse 一旦给了 filename，Starlette 默认就带
    ``Content-Disposition: attachment``——浏览器会把 PDF 当下载处理，
    iframe 里永远是空白，而且页面一打开就弹下载框。这是之前"PDF 栏看不到文件"
    和"自动下载"的同一个根因：默认必须是 inline。
    """
    pdf = pipeline.RUNS / run_id / "paper" / "main.pdf"
    if not pdf.exists():
        raise HTTPException(404, "PDF 尚未生成")
    return FileResponse(
        pdf,
        media_type="application/pdf",
        filename=f"econlab-{run_id}.pdf",
        content_disposition_type="attachment" if download else "inline",
    )


def _serve(run_id: str, rel: str, *, media_type: str, filename: str | None = None,
           inline: bool = False) -> FileResponse:
    target = (pipeline.RUNS / run_id / rel)
    if not target.exists():
        raise HTTPException(404, f"{rel} 尚未生成")
    if filename is None:
        return FileResponse(target, media_type=media_type)
    return FileResponse(
        target,
        media_type=media_type,
        filename=filename,
        content_disposition_type="inline" if inline else "attachment",
    )


@app.get("/api/runs/{run_id}/paper.docx")
def paper_docx(run_id: str) -> FileResponse:
    """Word 版论文。Word 文档浏览器没法内嵌渲染，所以直接当附件发。"""
    return _serve(
        run_id, "paper/main.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=f"econlab-{run_id}.docx",
    )


@app.get("/api/runs/{run_id}/analysis.do")
def analysis_do(run_id: str) -> FileResponse:
    """Stata do 文件：下载后可以直接改路径跑。"""
    return _serve(
        run_id, "analysis.do",
        media_type="text/plain; charset=utf-8",
        filename=f"econlab-{run_id}.do",
    )


@app.get("/api/runs/{run_id}/panel.csv")
def panel_csv(run_id: str) -> FileResponse:
    """整理后的分析面板——do 文件要读的就是它。"""
    return _serve(
        run_id, "data/panel.csv",
        media_type="text/csv; charset=utf-8",
        filename=f"econlab-{run_id}-panel.csv",
    )


@app.get("/api/runs/{run_id}/main.tex")
def main_tex(run_id: str) -> FileResponse:
    return _serve(
        run_id, "paper/main.tex",
        media_type="text/plain; charset=utf-8",
        filename=f"econlab-{run_id}.tex",
    )


@app.get("/api/runs/{run_id}/method_compare.pdf")
def method_compare(run_id: str, download: int = 0) -> FileResponse:
    """标准误设定比较的独立 PDF：内联预览，需要时由页面上的按钮下载。"""
    return _serve(
        run_id, "method_compare.pdf",
        media_type="application/pdf",
        filename=f"econlab-{run_id}-method-compare.pdf",
        inline=not download,
    )


@app.get("/api/runs/{run_id}/file")
def file(run_id: str, path: str) -> FileResponse:
    base = (pipeline.RUNS / run_id).resolve()
    target = (base / path).resolve()
    # is_relative_to 比字符串前缀更严：runs/<id>-evil 这类同前缀兄弟目录也挡得住
    if not target.is_relative_to(base) or not target.exists() or target.is_dir():
        raise HTTPException(404, "文件不存在")
    # 不给 filename：否则 Starlette 会加 Content-Disposition: attachment，
    # 页面上的 <img> 会变成「一打开就下载」。PNG 由后缀自动推断为 image/png。
    return FileResponse(target)


# ---------------------------------------------------------------------------
# 文献检索 / 核验 / 观点归属：能力已实现在 literature 模块，这里只做 HTTP 暴露。
# 检索会触发外部 API 且耗时，统一放进线程池执行，避免阻塞事件循环。
# ---------------------------------------------------------------------------

@app.get("/api/literature/status")
def literature_status() -> dict:
    return literature_api.status()


@app.get("/api/literature/topics")
def literature_topics(run_id: str) -> dict:
    """从已有运行的 study/design 抽取检索主题（附英译预览）。"""
    try:
        return literature_api.topics_for_run(run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc


class LiteratureSearchRequest(BaseModel):
    topics: list[str] = []
    run_id: str | None = None
    per_topic: int = 5
    translate: bool = True
    use_crossref: bool = True
    verify: bool = True
    attribution: bool = False


@app.post("/api/literature/search")
async def literature_search(req: LiteratureSearchRequest) -> dict:
    """检索候选 → 元数据核验 → bibitem；可选观点归属核验。"""
    from concurrent.futures import ThreadPoolExecutor

    loop = asyncio.get_running_loop()

    def _work() -> dict:
        return literature_api.run_search(
            topics=req.topics,
            run_id=req.run_id,
            per_topic=req.per_topic,
            translate=req.translate,
            use_crossref=req.use_crossref,
            do_verify=req.verify,
            do_attribution=req.attribution,
        )

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            return await loop.run_in_executor(pool, _work)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
