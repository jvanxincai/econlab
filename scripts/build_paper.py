"""results/*.json -> tables -> figures -> main.tex -> PDF -> verification.

Run with the *analysis* interpreter (it needs matplotlib for the figures):

    .venv-analysis/Scripts/python.exe scripts/build_paper.py \
        --results runs/<id>/results --out runs/<id>/paper

Exits non-zero if the LaTeX build fails or the verification gate trips, so the
web layer and CI can use the exit code as the verdict.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.design import Design  # noqa: E402
from econlab.report.compile import compile_paper  # noqa: E402
from econlab.report.docx_export import build_docx  # noqa: E402
from econlab.report.manuscript import Results, compose  # noqa: E402
from econlab.report.manuscript_generic import compose_generic  # noqa: E402
from econlab.study import Study  # noqa: E402


def verify(out_dir: Path, results: Results, renders: dict, compile_result, truth: dict | None,
           *, generic: bool = False, term: str = "did", main_spec: str | None = None) -> dict:
    """Gates that can fail. Each returns a concrete list of problems."""
    problems: list[str] = []

    sidecar_ids = {cid for render in renders.values() for cid in render.claim_ids}
    cited = set(results.claims)
    unknown = sorted(cited - sidecar_ids)
    if unknown:
        problems.append(f"正文引用了 {len(unknown)} 个不存在的 claim: {unknown[:5]}")

    for tid, render in renders.items():
        # T1/T5/T6s/T4s 是描述统计与检验统计量，不是回归输出：它们的每个数都写在
        # values.json 里（按变量名/统计量名索引），没有 claim id 也不影响可追溯性。
        if not render.claim_ids and tid not in {"T1", "T5", "T6s", "T4s"}:
            problems.append(f"{tid}: 没有任何可追溯的系数单元格")

    if not compile_result.ok:
        problems.append(f"LaTeX 编译失败: {compile_result.errors[:3]}")
    if compile_result.pages < 6:
        problems.append(f"页数 {compile_result.pages} < 6，结构可能缺失")
    for kind, items in (compile_result.warnings or {}).items():
        if kind == "undefined_reference":
            problems.append(f"未定义的交叉引用: {items}")

    need = [main_spec] if generic else ["T2_c1", "T3_c1"]
    core = [c for c in need if c and not (results.dir / f"{c}.json").exists()]
    if core:
        problems.append(f"缺少核心结果文件: {core}")
    # 通用的面板回归只要勾了必做分析就是一篇完整论文：变量表 + 描述统计 + 基准回归。
    # 用 DID 剧本的门槛（4 张）去卡它会逼着用户勾一项可选分析，与"必做/可选"的分层矛盾。
    min_tables = 3 if generic else 4
    if len(renders) < min_tables:
        problems.append(f"只生成了 {len(renders)} 张表，低于这篇论文的下限 {min_tables} 张")

    # every table must be reachable from the protocol
    tex = (out_dir / "main.tex").read_text(encoding="utf-8")
    for tid in renders:
        if f"tables/{tid}" not in tex:
            problems.append(f"{tid} 已生成但未插入正文")

    return {
        "ok": not problems,
        "problems": problems,
        "claims_cited": len(cited),
        "claims_in_tables": len(sidecar_ids),
        "tables": len(renders),
        "pages": compile_result.pages,
        "pdf": compile_result.pdf_path,
        "truth_mean_att": (truth or {}).get("att_mean"),
        "base_estimate": results.coef(main_spec, term) if generic and main_spec
        else (results.coef("T3_c2") if results.has("T3_c2") else results.coef("T3_c1")),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default=str(ROOT / "fx/hdfe_two_way/protocol.golden.json"))
    ap.add_argument("--truth", default=str(ROOT / "fx/hdfe_two_way/truth.json"))
    ap.add_argument("--study", default=None, help="研究设定 JSON；缺省用内置示例")
    ap.add_argument("--design", default=None, help="研究设计 JSON；kind=panel 时走通用面板回归写作")
    args = ap.parse_args()

    out_dir = Path(args.out)
    protocol = json.loads(Path(args.protocol).read_text(encoding="utf-8"))
    truth = json.loads(Path(args.truth).read_text(encoding="utf-8")) if args.truth and Path(args.truth).exists() else None
    study = Study.load(Path(args.study)) if args.study else Study()
    if study.data_source == "upload":
        truth = None
        info_path = out_dir.parent / "data" / "info.json"
        if info_path.exists():
            info = json.loads(info_path.read_text(encoding="utf-8"))
            study.n_obs = info.get("n_obs")
            study.n_units = info.get("n_units")
            study.n_years = info.get("n_years")
            study.year_min = info.get("year_min")
            study.year_max = info.get("year_max")
            study.mapping = info.get("mapping") or {}
            study.notes = info.get("notes") or []
    if study.data_source == "synthetic" and truth:
        study = study.with_truth(truth.get("att_mean"))
    results = Results(args.results)

    design = Design.load(Path(args.design)) if args.design and Path(args.design).exists() else None
    generic = bool(design and design.is_panel)
    panel_info: dict = {}
    main_spec = None
    if generic:
        info_path = out_dir.parent / "data" / "panel_info.json"
        if not info_path.exists():
            print(f"[compose] 缺少 {info_path}，无法按研究设计写作")
            return 2
        panel_info = json.loads(info_path.read_text(encoding="utf-8"))
        plan_path = Path(args.results) / "_plan.json"
        if plan_path.exists():
            main_spec = "T2_" + json.loads(plan_path.read_text(encoding="utf-8")).get("main_col", "c1")
        study.n_obs = panel_info.get("n_obs")
        study.n_units = panel_info.get("n_units")
        study.n_years = panel_info.get("n_years")
        study.year_min = panel_info.get("year_min")
        study.year_max = panel_info.get("year_max")
        truth = None

    # 写作层需要的 plan（估计阶段写出的 _plan.json；generic 模式一定有）
    plan_json: dict = {}
    plan_path = Path(args.results) / "_plan.json"
    if plan_path.exists():
        try:
            plan_json = json.loads(plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            plan_json = {}

    print(f"[compose] design={'panel' if generic else 'did'} results={args.results} truth={'有' if truth else '无'}")
    info = compose_generic(results, panel_info, study, out_dir) if generic else compose(protocol, results, out_dir, truth, study)

    # ---- B 定位写作层：LLM 改写正文 + 保真门禁 ---------------------------
    # 默认开启；ECONLAB_NO_LLM_WRITE=1 可关闭改写（仍跑确定性门禁）。
    # 无密钥时 make_writer 返回 None，原模板照常构建，不阻塞。
    try:
        from econlab.writing import enhance

        enhanced = enhance(
            out_dir / "main.tex",
            results_dir=args.results, study=study,
            plan=plan_json,
            enabled=not bool(os.environ.get("ECONLAB_NO_LLM_WRITE")),
        )
        g = enhanced["guard"]
        print(f"[writing] llm={enhanced['used_llm']} 改写 {enhanced['changed']} 节, "
              f"门禁={'PASS' if g['ok'] else 'WARN'} (high={g['counts']['high']})")
        for f in g["findings"]:
            if f["severity"] == "high":
                print(f"  ! [{f['check']}] {f['message']}")
    except Exception as exc:  # noqa: BLE001 - 写作层是增强，不该让论文失败
        print(f"[writing] 跳过增强：{type(exc).__name__}: {exc}")

    for tid, render in info.tables.items():
        n_rows = sum(1 for line in render.tex.splitlines() if line.strip().endswith(r"\\"))
        print(f"  table {tid}: {n_rows} 行, {len(render.claim_ids)} 个可追溯系数")
    print(f"  figures: {', '.join(sorted(info.figures)) or '无'}")

    # ---- 复现包：Stata do 文件 -------------------------------------------------
    # 放在 run 根目录而不是 paper/ 下，因为它是"怎么做分析"的说明书，
    # 和排版产物不是一类东西。
    run_dir = out_dir.parent
    try:
        from econlab.report.dofile import write_do

        write_do(
            run_dir / "analysis.do",
            design=design or Design(),
            study=study,
            panel_info=panel_info,
            plan=plan_json,
            run_id=run_dir.name,
            root=".",
        )
        print("[bundle] analysis.do")
    except Exception as exc:  # noqa: BLE001 - 复现包缺一份不该让论文失败
        print(f"[bundle] do 文件生成失败：{exc}")

    print("[compile] latexmk -xelatex")
    comp = compile_paper(out_dir)
    print(f"  exit={comp.exit_code} pages={comp.pages} errors={len(comp.errors)} {comp.duration_ms}ms")
    if comp.errors:
        for err in comp.errors[:5]:
            print(f"  ! {err}")

    # Word 版：转不出来（没装 pandoc / 转换报错）只降级，不影响 PDF 与门禁。
    docx_ok, docx_msg = build_docx(out_dir)
    print(f"[docx] {'ok' if docx_ok else 'skip'} {docx_msg}")

    # 标准误设定对照：单独成篇，编译成功后复制到运行目录根部，供网页直接下载。
    compare_pdf = run_dir / "method_compare.pdf"
    cmp_dir = out_dir / "compare"
    if (cmp_dir / "main.tex").exists():
        cmp = compile_paper(cmp_dir)
        if cmp.ok and cmp.pdf_path:
            import shutil as _shutil

            _shutil.copyfile(cmp.pdf_path, compare_pdf)
            print(f"[compare] {cmp.pages} 页 -> {compare_pdf.name}")
        else:
            print(f"[compare] 编译失败：{cmp.errors[:2]}")
    compare_ok = compare_pdf.exists()

    report = verify(out_dir, results, info.tables, comp, truth, generic=generic, term="key", main_spec=main_spec)
    report["has_docx"] = docx_ok
    report["has_do"] = (run_dir / "analysis.do").exists()
    report["has_compare"] = compare_ok
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[verify] " + ("PASS" if report["ok"] else "FAIL"))
    for p in report["problems"]:
        print(f"  - {p}")
    base = report.get("base_estimate")
    print(
        f"[summary] {report['tables']} 张表, {report['claims_in_tables']} 个 claim, "
        f"正文引用 {report['claims_cited']} 个, {report['pages']} 页, "
        f"基准估计 {'%.3f' % base if base is not None else '--'}"
        + (f" vs 真值 {truth['att_mean']:.3f}" if truth else "（无真值对照）")
    )
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
