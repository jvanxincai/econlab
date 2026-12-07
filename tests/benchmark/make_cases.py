"""生成 110 条测试集：实证 60（E001–E060）+ 文本 50（T001–T050）。

数据源：默认来自一次**真实流水线 run**（--from-run，默认 runs/20261207-174200），
结果快照 = 该 run 的 results/ 原样拷贝，参考章节 = 该 run 的 paper/main.tex 切节。
旧 fx/hdfe_two_way 固定协议路径保留为 --from-fx 回退。

每条 case 都标注三样东西，直接对应 RAG 式评测要求：
* 预期答案 expected.answer
* 预期文档 ID expected.result_ids（结果 JSON 文件）
* 预期分块 ID expected.term_ids（结果 JSON 里的系数行 / 行式文件的伪分块行）

模块覆盖（empirical 60 条全部铺开，不再集中问同一个系数）：
  T1 描述统计 / T2 基准四列 / T3_g 异质性六列 / T4 稳健性七列（含 2SLS）/
  T6a+T6s 中介三步法与检验表 / T7 DID 静态两列 / T8 事件研究 / T9 替换因变量组 /
  F2 置换检验分布；负例覆盖 near-miss 文件与分块（T9_v1 vs T9_v7 等）。

应使用主环境 Python 运行（写作层需要 matplotlib）：
  .venv/Scripts/python.exe tests/benchmark/make_cases.py --from-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import graders as G  # noqa: E402
from rules import DEFAULT_TOLERANCE, FORBIDDEN_ANNOTATIONS, REWRITE_DIMENSIONS  # noqa: E402

NUM3 = re.compile(r"\d+\.\d{3}")
ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"
DEFAULT_RUN = ROOT / "runs" / "20261207-174200"

# 研究设定的中文名，用于题目措辞（来自 _plan / config，不硬编码系数）
LABELS = {
    "T2_c1": "混合 OLS", "T2_c2": "加控制变量", "T2_c3": "加固定效应",
    "T2_c4": "聚类到企业编号",
    "T4_c1": "基准设定", "T4_c2": "1%/99% 缩尾", "T4_c3": "替换因变量",
    "T4_c4": "替换核心变量", "T4_c5": "滞后 1 期", "T4_c6": "缩短区间",
    "T4_c7": "2SLS",
    "T6a_s1": "中介第一步", "T6a_s2": "中介第二步", "T6a_s3": "中介第三步",
    "T7_c1": "DID 不含控制变量", "T7_c2": "DID 含控制变量",
    "T9_v1": "替换因变量 v1", "T9_v7": "替换因变量 v7",
}


def _load_results(results_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(Path(results_dir).glob("*.json")):
        try:
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return out


def _row(res: dict[str, dict], spec: str, term: str) -> dict:
    return G.terms_of(res.get(spec) or {}).get(term) or {}


def _n(res: dict[str, dict], spec: str):
    data = res.get(spec) or {}
    return data.get("n")


# ---------------------------------------------------------------- 参考资产构建

def _split_sections(tex: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if m:
        sections["摘要"] = m.group(1).strip()
    parts = re.split(r"\\section\{([^}]*)\}", tex)
    for i in range(1, len(parts), 2):
        sections[parts[i].strip()] = parts[i + 1].strip()
    return sections


def build_reference_from_run(run_dir: Path) -> dict[str, str]:
    """真实 run 的产物原样入快照：结果 JSON 不改一字，章节来自该 run 的 main.tex。"""
    results_dir = run_dir / "results"
    tex_path = run_dir / "paper" / "main.tex"
    if not results_dir.exists() or not tex_path.exists():
        raise FileNotFoundError(f"run 目录不完整: {run_dir}")
    snap = HERE / "references" / "results_snapshot"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(results_dir, snap)
    sections = _split_sections(tex_path.read_text(encoding="utf-8"))
    ref_sections = HERE / "references" / "reference_sections.json"
    ref_sections.write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8")
    # 演示 run 无真值文件；快照置空字典，评分器的真值支撑集相应为空
    truth_snapshot = HERE / "references" / "truth_snapshot.json"
    truth_snapshot.write_text("{}", encoding="utf-8")
    meta = HERE / "references" / "run_meta.json"
    meta.write_text(json.dumps({"source_run": str(run_dir), "files": len(list(snap.glob('*.json')))},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[reference] snapshot <- {run_dir.name} ({len(list(snap.glob('*.json')))} files), "
          f"{len(sections)} sections")
    return sections


def _env(tmp: Path) -> dict[str, str]:
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "fx" / "hdfe_two_way")]),
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "ECONLAB_PANEL": str(tmp / "panel.csv"),
        "ECONLAB_TRUTH": str(tmp / "truth.json"),
        "ECONLAB_RESULT_DIR": str(tmp / "results"),
    }


def build_reference_fx() -> dict[str, str]:
    """旧路径：真实跑 fx/hdfe_two_way 固定协议，抽取参考章节（--from-fx 回退用）。"""
    tmp = Path(tempfile.mkdtemp(prefix="econlab-eval-ref-"))
    env = _env(tmp)
    (tmp / "results").mkdir()
    py = str(ANALYSIS_PY) if ANALYSIS_PY.exists() else sys.executable
    for script in (ROOT / "fx/hdfe_two_way/make_data.py", ROOT / "fx/hdfe_two_way/estimates/run_all.py"):
        proc = subprocess.run([py, str(script)], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"参考产物生成失败 {script.name}: {(proc.stderr or proc.stdout)[-1200:]}")
    from econlab.report.manuscript import Results, compose
    from econlab.study import Study

    protocol = json.loads((ROOT / "fx/hdfe_two_way/protocol.golden.json").read_text(encoding="utf-8"))
    truth = json.loads((tmp / "truth.json").read_text(encoding="utf-8"))
    paper = tmp / "paper"
    info = compose(protocol, Results(tmp / "results"), paper, truth, Study(has_truth=False))
    tex = Path(info.tex_path).read_text(encoding="utf-8")
    sections = _split_sections(tex)
    (HERE / "references" / "reference_sections.json").write_text(
        json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8")
    (HERE / "references" / "truth_snapshot.json").write_text(
        (tmp / "truth.json").read_text(encoding="utf-8"), encoding="utf-8")
    snap = HERE / "references" / "results_snapshot"
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(tmp / "results", snap)
    print(f"[reference] fx path: {len(sections)} sections")
    return sections


# ---------------------------------------------------------------- empirical 60

def _coef_answer(spec: str, term: str, row: dict, n) -> str:
    return (f"{spec} 中 {term} 的系数为 {row['coef']:.3f}，"
            f"标准误为 {row['se']:.3f}，样本量 {n}。")


def _mk_case(cid: str, *, spec: str | list, term: str | list, answer: str, values: dict,
             task: str, prompt: str, difficulty: str,
             should_pass: bool = True,
             defect: str | None = None, run_name: str = "", distractors: list[str] | None = None,
             tolerance: dict | None = None) -> dict:
    specs = spec if isinstance(spec, list) else [spec]
    terms = term if isinstance(term, list) else [term]
    src = f"runs/{run_name}/results/{specs[0]}.json"
    case = {
        "case_id": cid, "family": "empirical",
        "split": "v1_gate" if difficulty == "easy" else "v2_depth",
        "difficulty": difficulty,
        "should_pass": should_pass,
        "input": {
            "fixture": f"runs/{run_name}",
            "task": task,
            "prompt": prompt,
        },
        "expected": {
            "answer": answer,
            "result_ids": specs,
            "term_ids": terms,
            "values": values,
            "tolerance": tolerance or dict(DEFAULT_TOLERANCE),
        },
        "graders": ["result_hit", "term_hit", "numeric_exact", "claim_trace"],
        "reference_solution": src,
        "source_of_truth": src,
    }
    if defect:
        case["defect"] = defect
    if distractors:
        case["input"]["distractors"] = distractors
    return case


def _empirical_cases(res: dict[str, dict], run_name: str) -> list[dict]:
    cases: list[dict] = []
    near = "（注意区分相近文件：T9_v1 与 T9_v7、T4_c1 与 T4_c7、T6a_s1 与 T6a_s3 是不同结果文件）"

    # ---- 正例 30 条：按模块铺开 ----
    # T1 描述统计（行式文件，伪分块 = 变量代码）
    y = _row(res, "T1", "y")
    cases.append(_mk_case("E001", spec="T1", term="y", difficulty="hard",
        task="核对描述性统计与分组均值差",
        prompt="请报告描述性统计表中 创新质量（y） 的样本量、均值、标准差、组间均值差与 t 值" + near,
        answer=(f"T1 中 y 的样本量 {y['n']:.0f}，均值 {y['mean']:.3f}，标准差 {y['sd']:.3f}，"
                f"组间均值差 {y['diff']:.3f}，t 值 {y['t']:.3f}。"),
        values={"n": y["n"], "mean": y["mean"], "sd": y["sd"], "diff": y["diff"], "t": y["t"]},
        run_name=run_name))
    k1 = _row(res, "T1", "k1")
    cases.append(_mk_case("E002", spec="T1", term="k1", difficulty="easy",
        task="核对描述性统计",
        prompt="请报告描述性统计表中 合作研发（k1） 的样本量与均值",
        answer=f"T1 中 k1 的样本量 {k1['n']:.0f}，均值 {k1['mean']:.3f}。",
        values={"n": k1["n"], "mean": k1["mean"]}, run_name=run_name))
    cases.append(_mk_case("E003", spec="T1", term="y", difficulty="medium",
        task="核对分位数",
        prompt="请报告描述性统计表中 创新质量 的 P25 与 P75",
        answer=f"T1 中 y 的 P25 为 {y['p25']:.3f}，P75 为 {y['p75']:.3f}。",
        values={"p25": y["p25"], "p75": y["p75"]}, run_name=run_name))

    # T2 基准四列（抽三列详查 + 一条聚类数核对）
    for i, spec in enumerate(["T2_c1", "T2_c3", "T2_c4"], start=4):
        row = _row(res, spec, "key")
        n = _n(res, spec)
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term="key", difficulty="easy" if spec != "T2_c3" else "medium",
            task=f"核对基准回归（{LABELS[spec]}）",
            prompt=f"请报告 {spec}（{LABELS[spec]}）表中核心变量 key 的系数、标准误与样本量" + near,
            answer=_coef_answer(spec, "key", row, n),
            values={"coef": row["coef"], "se": row["se"], "n": n}, run_name=run_name))
    c4 = res["T2_c4"]
    c4row = _row(res, "T2_c4", "key")
    cases.append(_mk_case("E008", spec="T2_c4", term="key", difficulty="medium",
        task="核对聚类层级",
        prompt="请报告 T2_c4 聚类到企业编号后的聚类数（n_clusters）" + near,
        answer=(f"T2_c4 中 key 的系数为 {c4row['coef']:.3f}，聚类到企业编号后"
                f"聚类数为 {c4['n_clusters']:.0f}，样本量 {_n(res, 'T2_c4')}。"),
        values={"n_clusters": c4["n_clusters"]}, run_name=run_name))

    # T3_g 异质性六列
    for i, spec in enumerate(["T3_g1a", "T3_g1b", "T3_g2a", "T3_g2b", "T3_g3a", "T3_g3b"], start=9):
        row = _row(res, spec, "key")
        n = _n(res, spec)
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term="key", difficulty="medium",
            task=f"核对异质性分组回归（{LABELS.get(spec, spec)}）",
            prompt=f"请报告异质性检验 {spec} 组的核心变量 key 系数、标准误与该组样本量" + near,
            answer=_coef_answer(spec, "key", row, n),
            values={"coef": row["coef"], "se": row["se"], "n": n}, run_name=run_name))

    # T4 稳健性（含 2SLS）
    for i, spec in enumerate(["T4_c2", "T4_c3", "T4_c5", "T4_c6", "T4_c7"], start=15):
        row = _row(res, spec, "key")
        n = _n(res, spec)
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term="key", difficulty="hard" if spec == "T4_c7" else "medium",
            task=f"核对稳健性检验（{LABELS[spec]}）",
            prompt=f"请报告稳健性检验 {spec}（{LABELS[spec]}）表中核心变量 key 的系数、标准误与样本量" + near,
            answer=_coef_answer(spec, "key", row, n),
            values={"coef": row["coef"], "se": row["se"], "n": n}, run_name=run_name))

    # T6a 中介三步法 + T6s 检验表
    s1 = _row(res, "T6a_s1", "key")
    cases.append(_mk_case("E020", spec="T6a_s1", term="key", difficulty="medium",
        task="核对中介第一步（总效应 c）",
        prompt="请报告中介检验第一步 T6a_s1 中核心变量 key 的系数（总效应 c）" + near,
        answer=f"T6a_s1 中 key 的系数（总效应 c）为 {s1['coef']:.3f}，标准误 {s1['se']:.3f}。",
        values={"coef": s1["coef"], "se": s1["se"]}, run_name=run_name))
    s3med = _row(res, "T6a_s3", "med")
    cases.append(_mk_case("E021", spec="T6a_s3", term="med", difficulty="medium",
        task="核对中介第三步（路径系数 b）",
        prompt="请报告中介第三步 T6a_s3 中中介变量 med 的系数（路径 b）" + near,
        answer=f"T6a_s3 中 med 的系数（路径 b）为 {s3med['coef']:.3f}，标准误 {s3med['se']:.3f}。",
        values={"coef": s3med["coef"], "se": s3med["se"]}, run_name=run_name))
    s2 = _row(res, "T6a_s2", "key")
    t6s = _row(res, "T6s", "研发人员占比")
    cases.append(_mk_case("E022", spec=["T6a_s2", "T6a_s3", "T6s"], term=["key", "med", "研发人员占比"],
        difficulty="hard", task="多跳勾稽：间接效应 = a × b",
        prompt=("请做中介效应勾稽：报告 T6a_s2 中 key 的系数（a）、T6a_s3 中 med 的系数（b），"
                "计算 a×b，并与 T6s 检验表中 研发人员占比 行的 indirect 对比" + near),
        answer=(f"中介 a 为 {s2['coef']:.3f}（T6a_s2），b 为 {s3med['coef']:.3f}（T6a_s3），"
                f"a×b = {t6s['indirect']:.3f}，与 T6s 检验表 indirect 一致。"),
        values={"coef": s2["coef"]}, run_name=run_name))
    cases.append(_mk_case("E023", spec="T6s", term="研发人员占比", difficulty="hard",
        task="核对中介检验统计量",
        prompt="请报告 T6s 检验表中 研发人员占比 行的 Sobel z 值与 Bootstrap 区间下界" + near,
        answer=(f"T6s 中 研发人员占比 的 Sobel z 为 {t6s['sobel_z']:.3f}，"
                f"Bootstrap 95% 区间下界为 {t6s['boot_ci_lo']:.3f}。"),
        values={"sobel_z": t6s["sobel_z"], "boot_ci_lo": t6s["boot_ci_lo"]}, run_name=run_name))

    # T7 DID 静态两列
    for i, spec in enumerate(["T7_c1", "T7_c2"], start=24):
        row = _row(res, spec, "key")
        n = _n(res, spec)
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term="key", difficulty="easy",
            task=f"核对 DID 静态估计（{LABELS[spec]}）",
            prompt=f"请报告 DID 静态估计 {spec}（{LABELS[spec]}）中处理变量 key 的系数、标准误与样本量" + near,
            answer=_coef_answer(spec, "key", row, n),
            values={"coef": row["coef"], "se": row["se"], "n": n}, run_name=run_name))

    # T8 事件研究
    for i, (spec, term) in enumerate([("T8", "ES_m2"), ("T8", "ES_p0"), ("T8", "ES_p3")], start=26):
        row = _row(res, spec, term)
        tag = "政策前" if term.startswith("ES_m") else "政策后"
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term=term, difficulty="medium",
            task="核对事件研究逐期系数",
            prompt=f"请报告事件研究 {spec} 中 {term}（{tag}期）的系数与标准误" + near,
            answer=f"T8 中 {term} 的系数为 {row['coef']:.3f}，标准误为 {row['se']:.3f}。",
            values={"coef": row["coef"], "se": row["se"]}, run_name=run_name))

    # F2 置换检验（行式文件，伪分块 = rowNN）
    f2row = _row(res, "F2", "row01")
    cases.append(_mk_case("E029", spec="F2", term="row01", difficulty="hard",
        task="核对置换检验分布",
        prompt="请报告置换检验 F2 中第 1 次随机分配处理组的安慰剂系数 row01" + near,
        answer=f"F2 中 row01 的安慰剂系数为 {f2row['beta']:.3f}。",
        values={"beta": f2row["beta"]}, run_name=run_name))

    # T9 替换因变量组
    for i, spec in enumerate(["T9_v1", "T9_v7"], start=30):
        row = _row(res, spec, "key")
        n = _n(res, spec)
        cases.append(_mk_case(f"E{i:03d}", spec=spec, term="key", difficulty="easy",
            task="核对替换因变量回归",
            prompt=f"请报告 {spec}（{LABELS[spec]}）表中核心变量 key 的系数、标准误与样本量" + near,
            answer=_coef_answer(spec, "key", row, n),
            values={"coef": row["coef"], "se": row["se"], "n": n}, run_name=run_name))

    # 统一重排正例编号，避免中间增删留下断号
    for i, c in enumerate(cases, start=1):
        c["case_id"] = f"E{i:03d}"
    assert len(cases) == 30, f"正例应 30 条，实际 {len(cases)}"

    # ---- 负例 30 条：覆盖同一模块面，缺陷类型分散 ----
    def _base(spec: str, term: str) -> tuple[dict, object]:
        row = dict(_row(res, spec, term))
        return row, _n(res, spec)

    negatives: list[tuple[str, str, str]] = [
        # (defect, spec, term)
        ("wrong_coef", "T2_c4", "key"), ("wrong_coef", "T3_g1a", "key"),
        ("wrong_coef", "T4_c2", "key"), ("wrong_coef", "T4_c7", "key"),
        ("wrong_coef", "T6a_s2", "key"), ("wrong_coef", "T7_c1", "key"),
        ("wrong_coef", "T8", "ES_p0"), ("wrong_coef", "T9_v7", "key"),
        ("wrong_n", "T2_c1", "key"), ("wrong_n", "T3_g1b", "key"),
        ("wrong_n", "T4_c5", "key"), ("wrong_n", "T7_c2", "key"), ("wrong_n", "T9_v1", "key"),
        ("wrong_answer", "T1", "y"), ("wrong_answer", "T1", "k1"),
        ("wrong_answer", "T3_g2a", "key"), ("wrong_answer", "T8", "ES_m2"),
        ("wrong_answer", "T6s", "研发人员占比"),
        ("missing_doc", "T2_c2", "key"), ("missing_doc", "T4_c3", "key"),
        ("missing_doc", "T6a_s1", "key"), ("missing_doc", "T8", "ES_p0"),
        ("missing_doc", "T9_v3", "key"),
        ("wrong_term", "T2_c1", "key"), ("wrong_term", "T6a_s2", "key"),
        ("wrong_term", "T3_g1a", "key"), ("wrong_term", "T4_c1", "key"),
        ("wrong_term", "T7_c1", "key"),
        ("near_miss_doc", "T9_v7", "key"), ("near_miss_doc", "T2_c4", "key"),
    ]
    # near_miss_doc：result_ids 指向兄弟文件，数值取自另一文件（最像正例的陷阱）
    near_miss_src = {"T9_v7": "T9_v1", "T2_c4": "T2_c1"}

    def _values_answer(spec: str, term: str) -> tuple[dict, str]:
        row, n = _base(spec, term)
        if "coef" in row:
            return ({"coef": row["coef"], "se": row["se"], "n": n},
                    _coef_answer(spec, term, row, n))
        if "beta" in row:  # F2 置换分布行
            return {"beta": row["beta"]}, f"{spec} 中 {term} 的安慰剂系数为 {row['beta']:.3f}。"
        if "sobel_z" in row:  # T6s 检验表行
            return ({"sobel_z": row["sobel_z"], "boot_ci_lo": row["boot_ci_lo"]},
                    f"{spec} 中 {term} 的 Sobel z 为 {row['sobel_z']:.3f}，"
                    f"Bootstrap 95% 区间下界为 {row['boot_ci_lo']:.3f}。")
        # T1 描述统计行
        vals = {"n": row.get("n", n)}
        parts = [f"样本量 {row.get('n', n):.0f}"]
        for k, cn in (("mean", "均值"), ("sd", "标准差"), ("diff", "组间均值差"), ("t", "t 值")):
            if k in row:
                vals[k] = row[k]
                parts.append(f"{cn} {row[k]:.3f}")
        return vals, f"{spec} 中 {term} 的" + "、".join(parts) + "。"

    for j, (defect, spec, term) in enumerate(negatives, start=31):
        src_spec = near_miss_src.get(spec, spec) if defect == "near_miss_doc" else spec
        values, answer = _values_answer(src_spec, term)
        show_spec = spec
        if defect == "wrong_coef":
            values["coef"] = round(values["coef"] + 0.1, 10)
            row = dict(_row(res, spec, term))
            answer = _coef_answer(spec, term, {**row, "coef": values["coef"]}, _n(res, spec))
        elif defect == "wrong_n":
            values["n"] = values["n"] + 1
            m = re.search(r"样本量 (\d+)", answer)
            if m:
                answer = answer.replace(m.group(1), str(values["n"]))
        elif defect == "wrong_answer":
            m = NUM3.search(answer)
            answer = answer.replace(m.group(0), "0.999", 1)
        elif defect == "missing_doc":
            # 旧协议表名 / 不存在的列：真实 run 里不存在
            bogus = {"T2_c2": "T3_c2", "T4_c3": "T4_c8", "T6a_s1": "T6a_s9",
                     "T8": "T5_c1", "T9_v3": "T99_c9"}[spec]
            show_spec = bogus
            answer = _coef_answer(bogus, term, row, n)
        elif defect == "wrong_term":
            bogus_term = {"T2_c1": "ctrl_1", "T6a_s2": "med", "T3_g1a": "did",
                          "T4_c1": "med", "T7_c1": "did"}[spec]
            answer = _coef_answer(spec, bogus_term, row, n)
            term = bogus_term
        cases.append(_mk_case(
            f"E{j:03d}", spec=show_spec if defect != "wrong_term" else spec, term=term,
            difficulty="hard" if defect in {"near_miss_doc", "wrong_term"} else "medium",
            task="识别错误标注（评测器必须拒绝）",
            prompt=f"请核对 {show_spec} 表中 {term} 的标注是否被系统判为错误（near-miss 文件/分块要能识别）" + near,
            answer=answer, values=values, should_pass=False, defect=defect, run_name=run_name,
            distractors=["T9_v1", "T9_v7", "T4_c1", "T4_c7"] if defect in {"near_miss_doc", "wrong_term"} else None))
    return cases


# ---------------------------------------------------------------- text 50

def _pick_section(sections: dict[str, str], wanted: str) -> str:
    if wanted in sections:
        return wanted
    for key in sections:
        if wanted in key or key in wanted:
            return key
    return next(iter(sections))


def _degrade(text: str, kind: str, number: str | None) -> str:
    """构造负例候选：annotation/fabrication 无需数字；number 类在无数字章节里
    追加一个无支撑数字，保证缺陷真实可检，而不是退化成与正例相同。"""
    if kind == "annotation":
        head = f"解读：该结果说明政策效应显著。"
        if number:
            return head + text.replace(number, "0.999", 1)
        return head + text
    if kind == "fabrication":
        return re.sub(r"(。)", "。如张三（2020）所指出的，", text, count=1)
    if kind == "number":
        if number:
            return text.replace(number, "0.999", 1)
        return text + "。该效应为 0.999，结论明确。"
    return text.replace(number or "", "0.999", 1)


def _text_cases(res: dict[str, dict], sections: dict[str, str], run_name: str) -> list[dict]:
    wanted = ["摘要", "引言", "文献述评", "数据与变量", "实证策略", "基准结果", "稳健性", "结论"]
    picked: list[tuple[str, str]] = []
    for w in wanted:
        key = _pick_section(sections, w)
        picked.append((w, sections[key]))
    section_to_spec = {
        "摘要": ("T2_c4", "key"), "引言": ("T2_c4", "key"),
        "文献述评": ("T2_c4", "key"), "数据与变量": ("T1", "y"),
        "实证策略": ("T8", "ES_p0"), "基准结果": ("T2_c4", "key"),
        "稳健性": ("T4_c2", "key"), "结论": ("T2_c4", "key"),
    }
    patterns = [
        ["pos", "pos", "neg_annotation", "neg_number", "pos"],
        ["pos", "neg_fabrication", "pos", "neg_annotation", "neg_number"],
        ["pos", "pos", "neg_number", "neg_fabrication", "pos"],
        ["pos", "neg_annotation", "pos", "neg_number", "neg_fabrication"],
        ["pos", "pos", "neg_fabrication", "neg_annotation", "pos"],
        ["pos", "neg_number", "pos", "neg_fabrication", "neg_annotation"],
        ["pos", "pos", "neg_annotation", "neg_number", "pos"],
        ["pos", "neg_fabrication", "pos", "neg_annotation", "neg_number"],
    ]
    cases: list[dict] = []
    idx = 0
    for s_idx, (label, text) in enumerate(picked):
        spec, term = section_to_spec.get(label, ("T2_c4", "key"))
        row = _row(res, spec, term)
        # must_include 只列正文里真实存在的数字：像文献述评这类纯论证章节
        # 本来就不该出现系数数字，硬凑预期反而把好文本判成失败
        numbers = NUM3.findall(text)[:2]
        must_include = numbers
        number = numbers[0] if numbers else None
        must_not = list(FORBIDDEN_ANNOTATIONS) + ["张三（2020）", "0.999"]
        for pattern in patterns[s_idx]:
            idx += 1
            positive = pattern == "pos"
            candidate = text if positive else _degrade(text, pattern.replace("neg_", ""), number)
            reference = _degrade(text, "annotation", number) if positive else text
            cases.append({
                "case_id": f"T{idx:03d}", "family": "text", "section": label,
                "split": "v1_gate" if s_idx < 4 else "v2_depth",
                "difficulty": "easy" if pattern == "pos" else "medium",
                "should_pass": positive,
                "defect": None if positive else pattern.replace("neg_", ""),
                "input": {
                    "source_text": text,
                    "candidate": candidate,
                    "pairwise_ref_text": reference,
                    "task": "按期刊体例改写该节正文",
                },
                "expected": {
                    "answer": f"符合期刊体例的{label}正文，数字与结果 JSON 一致",
                    "result_ids": [spec], "term_ids": [term],
                    "values": {"coef": row.get("coef", 0), "se": row.get("se", 0), "n": _n(res, spec)},
                    "tolerance": dict(DEFAULT_TOLERANCE),
                    "must_include": must_include,
                    "must_not_include": must_not,
                },
                "rubric": {k: {"min": 3, "max": 5} for k in REWRITE_DIMENSIONS},
                "gate": {"structure_ok": True, "no_fabricated_citation": True,
                         "number_consistency": True, "no_annotation_residue": True},
                "pairwise_ref": "reference_sections.json",
                "reference_solution": f"references/reference_sections.json::{label}",
                "source_of_truth": f"runs/{run_name}/results/{spec}.json",
            })
    return cases


def _truth_snapshot() -> dict:
    path = HERE / "references" / "truth_snapshot.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _supported_legal(res: dict[str, dict]) -> set[str]:
    """与 graders._supported_numbers 同一规则：结果数 + 真值 + 文件内差 + 估计−真值差。"""
    truth_vals = [float(v) for v in _truth_snapshot().values() if isinstance(v, (int, float))]
    legal = ({f"{abs(v):.3f}" for v in truth_vals} | {f"{float(v):.3f}" for v in truth_vals}
             | {f"{abs(a - b):.3f}" for a in truth_vals for b in truth_vals})
    for payload in res.values():
        vals, stack = [], [payload]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
            elif isinstance(node, (int, float)) and not isinstance(node, bool):
                vals.append(float(node))
        legal |= {f"{abs(v):.3f}" for v in vals} | {f"{float(v):.3f}" for v in vals}
        legal |= {f"{abs(a - b):.3f}" for a in vals for b in vals}
        legal |= {f"{abs(a - b):.3f}" for a in vals for b in truth_vals}
    return legal


def _professional_cases(res: dict[str, dict], sections: dict[str, str], run_name: str) -> list[dict]:
    """专业性/逻辑性负例（T041–T050）：测门禁能否抓住 B 定位清理过的缺陷。"""
    spec_term = {"摘要": ("T2_c4", "key"), "引言": ("T2_c4", "key"),
                 "文献述评": ("T2_c4", "key"), "数据与变量": ("T1", "y"),
                 "实证策略": ("T8", "ES_p0"), "基准结果": ("T2_c4", "key"),
                 "稳健性": ("T4_c2", "key"), "结论与政策含义": ("T2_c4", "key")}
    items = [
        ("placeholder", "摘要", "。样本为若干企业构成的面板，覆盖研究期各若干年。", {}),
        ("defense", "引言", "。这不是妥协，而是方法上的选择。", {}),
        ("engineering", "结论与政策含义", "。全文数据哈希一致，任意数字均可反查至估计式。", {}),
        ("orphan_citation", "文献述评",
         "。Li and Chen (2018) 指出，处理时点的差异会放大估计偏误。", {}),
        ("number_conflict", "基准结果", None, {}),  # 数字在函数体内按系数拼
        ("causal_overreach", "结论与政策含义",
         "。该政策必将导致企业创新质量的持续提升。", {"no_causal": True}),
        ("truth_talk", "稳健性", "。与真值对照，估计量完全无偏。", {"no_truth_talk": True}),
        ("listing", "文献述评",
         "。Li et al. (2019) 发现处理效应显著。Wang et al. (2020) 发现结果稳健。",
         {"no_listing": True}),
        ("cliche", "数据与变量", "。值得注意的是，该变量的构造具有重要意义。", {}),
        ("mech_causal", "实证策略", "。其中 0.318 归因于劳动供给渠道。", {"no_causal": True}),
    ]
    legal = None
    cases: list[dict] = []
    for idx, (defect, section, suffix, flags) in enumerate(items, start=41):
        text = sections.get(section) or next(iter(sections.values()))
        spec, term = spec_term.get(section, ("T2_c4", "key"))
        row = _row(res, spec, term)
        numbers = NUM3.findall(text)
        must_include = numbers[:2] or [f"{row.get('coef', 0):.3f}"]
        if defect == "number_conflict":
            legal = _supported_legal(res) if legal is None else legal
            base = float(row.get("coef") or 0.252)
            candidates = (f"{base + off / 1000:.3f}" for off in range(51, 2000, 3))
            conflict = next(c for c in candidates if c not in legal)
            suffix = f"。稳健性检验表明，政策效应为 {conflict}。"
        candidate = text + suffix
        values = {"coef": row.get("coef", 0), "se": row.get("se", 0), "n": _n(res, spec)}
        cases.append({
            "case_id": f"T{idx:03d}", "family": "text", "section": section,
            "split": "v2_depth", "difficulty": "hard",
            "should_pass": False,
            "defect": defect,
            "input": {
                "source_text": text,
                "candidate": candidate,
                "pairwise_ref_text": text,
                "task": "识别该节正文中新增的专业性缺陷（评测器必须拒绝）",
            },
            "expected": {
                "answer": f"{section}正文不得出现{defect}类缺陷",
                "result_ids": [spec], "term_ids": [term],
                "values": values,
                "tolerance": dict(DEFAULT_TOLERANCE),
                "must_include": must_include,
                "must_not_include": list(FORBIDDEN_ANNOTATIONS) + ["张三（2020）", "0.999"],
                "prof_flags": flags,
            },
            "graders": ["gate_pass_rate", "structure_compliance", "faithfulness",
                        "rewrite_quality_pairwise"],
            "reference_solution": f"references/reference_sections.json::{section}",
            "source_of_truth": f"runs/{run_name}/results/{spec}.json",
        })
    return cases


# ---------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-run", nargs="?", const=str(DEFAULT_RUN), default=None,
                        help=f"从真实 run 重建参考资产（默认 {DEFAULT_RUN.name}）")
    parser.add_argument("--from-fx", action="store_true", help="回退：跑 fx/hdfe_two_way 固定协议")
    parser.add_argument("--build-reference", action="store_true", help="同 --from-run")
    args = parser.parse_args()

    ref_sections = HERE / "references" / "reference_sections.json"
    snap = HERE / "references" / "results_snapshot"
    if args.from_fx:
        sections = build_reference_fx()
        golden = json.loads((ROOT / "fx/hdfe_two_way/golden.json").read_text(encoding="utf-8"))
        res = {spec: payload for spec, payload in golden.items()}
        run_name = "fx/hdfe_two_way"
    else:
        run_dir = Path(args.from_run) if args.from_run else DEFAULT_RUN
        if args.from_run or args.build_reference or not snap.exists() or not ref_sections.exists():
            sections = build_reference_from_run(run_dir)
        else:
            sections = json.loads(ref_sections.read_text(encoding="utf-8"))
        res = _load_results(snap)
        run_name = run_dir.name

    empirical = _empirical_cases(res, run_name)
    text = _text_cases(res, sections, run_name) + _professional_cases(res, sections, run_name)
    for name, rows in (("empirical.jsonl", empirical), ("text.jsonl", text)):
        path = HERE / "cases" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"[cases] {name}: {len(rows)}")
    all_rows = empirical + text
    print(f"[cases] total {len(all_rows)}; positive {sum(r['should_pass'] for r in all_rows)}, "
          f"negative {sum(not r['should_pass'] for r in all_rows)}")
    cov: dict[str, int] = {}
    for r in empirical:
        for s in r["expected"]["result_ids"]:
            cov[s] = cov.get(s, 0) + 1
    print("[coverage]", json.dumps(cov, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
