"""真实跑评测：调用 econlab 的估计与写作产物，计算 8 个指标并出报告。

用法（主环境 Python）：
  .venv/Scripts/python.exe tests/benchmark/run_eval.py --validate
  .venv/Scripts/python.exe tests/benchmark/run_eval.py --trials 3

--validate 用 golden + 参考章节验证 grader 本身；--trials 才真实跑 agent。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from econlab.report.manuscript import Results, compose  # noqa: E402
from econlab.study import Study  # noqa: E402

import graders as G  # noqa: E402
import llm_writer  # noqa: E402
import rules as R  # noqa: E402

ANALYSIS_PY = ROOT / ".venv-analysis" / "Scripts" / "python.exe"


def load_cases(suite: str) -> list[dict]:
    files = []
    if suite in {"all", "empirical"}:
        files.append(HERE / "cases" / "empirical.jsonl")
    if suite in {"all", "text"}:
        files.append(HERE / "cases" / "text.jsonl")
    out: list[dict] = []
    for path in files:
        out.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return out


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


def _split_sections(tex: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S)
    if m:
        sections["摘要"] = m.group(1).strip()
    parts = re.split(r"\\section\{([^}]*)\}", tex)
    for i in range(1, len(parts), 2):
        sections[parts[i].strip()] = parts[i + 1].strip()
    return sections


def _source_run_dir() -> Path:
    """测试集数据源 run：优先 run_meta.json 记录，回退默认演示 run。"""
    meta = HERE / "references" / "run_meta.json"
    if meta.exists():
        try:
            src = json.loads(meta.read_text(encoding="utf-8")).get("source_run")
            if src and Path(src).exists():
                return Path(src)
        except (OSError, ValueError):
            pass
    return ROOT / "runs" / "20261207-174200"


def run_trial(trial: int) -> tuple[G.Artifacts, Path]:
    """一次 trial：独立临时目录，真实跑 面板示例数据 → 逐列估计 → 按设计写作。

    与参考快照同一条确定性流水线（make_data 固定种子），产物应与快照一致；
    若估计层回归（系数漂移、文件缺失），正例会在评审中真实掉分——这正是评测要抓的。
    """
    run_dir = _source_run_dir()
    tmp = Path(tempfile.mkdtemp(prefix=f"econlab-eval-t{trial}-"))
    design_path = tmp / "design.json"
    design_path.write_text((run_dir / "design.json").read_text(encoding="utf-8"), encoding="utf-8")
    py = str(ANALYSIS_PY) if ANALYSIS_PY.exists() else sys.executable
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "fx")]),
        "PYTHONIOENCODING": "utf-8",
        "MPLBACKEND": "Agg",
        "OMP_NUM_THREADS": "1",
        "ECONLAB_PANEL": str(tmp / "data" / "panel.csv"),
        "ECONLAB_DESIGN": str(design_path),
    }
    steps = [
        (ROOT / "fx/generic_demo/make_data.py", []),
        (ROOT / "scripts/estimate_generic.py",
         ["--panel", str(tmp / "data" / "panel.csv"), "--info", str(tmp / "data" / "panel_info.json"),
          "--out", str(tmp / "results"), "--design", str(design_path)]),
        (ROOT / "scripts/build_paper.py",
         ["--results", str(tmp / "results"), "--out", str(tmp / "paper"),
          "--design", str(design_path)]),
    ]
    for script, extra in steps:
        proc = subprocess.run([py, str(script), *extra], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=900)
        if proc.returncode != 0:
            # build_paper 在本机缺 latexmk/xelatex 时 verify FAIL 会以非零码退出，
            # 但 main.tex / tables / analysis.do 均已产出——评测只依赖这些文本产物，
            # LaTeX 编译失败不算 trial 失败；真正缺文件才算。
            if script.name == "build_paper.py" and (tmp / "paper" / "main.tex").exists():
                print(f"[trial {trial}] build_paper 非零退出（LaTeX 缺失可容忍），继续评分")
                continue
            raise RuntimeError(f"trial {trial} 执行失败 {script.name}: "
                               f"{((proc.stderr or '') + (proc.stdout or ''))[-1200:]}")

    paper = tmp / "paper"
    tex = (paper / "main.tex").read_text(encoding="utf-8")
    table_text = "\n".join(p.read_text(encoding="utf-8") for p in (paper / "tables").glob("*.tex"))
    sections = _split_sections(tex)
    art = G.Artifacts(
        results_dir=tmp / "results", paper_dir=paper, main_tex=tex,
        all_text=tex + "\n" + table_text, sections=sections, claims=[],
        references_text=sections.get("参考文献", ""),
    )
    return art, tmp


def run_trial_fx(trial: int) -> tuple[G.Artifacts, Path]:
    """旧路径 trial：fx/hdfe_two_way 固定协议（配合 make_cases --from-fx 生成时用）。"""
    tmp = Path(tempfile.mkdtemp(prefix=f"econlab-eval-t{trial}-"))
    env = _env(tmp)
    (tmp / "results").mkdir(parents=True, exist_ok=True)
    py = str(ANALYSIS_PY) if ANALYSIS_PY.exists() else sys.executable
    for script in (ROOT / "fx/hdfe_two_way/make_data.py", ROOT / "fx/hdfe_two_way/estimates/run_all.py"):
        proc = subprocess.run([py, str(script)], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"trial {trial} 执行失败 {script.name}: {(proc.stderr or proc.stdout)[-1200:]}")

    protocol = json.loads((ROOT / "fx/hdfe_two_way/protocol.golden.json").read_text(encoding="utf-8"))
    truth = json.loads((tmp / "truth.json").read_text(encoding="utf-8"))
    paper = tmp / "paper"
    info = compose(protocol, Results(tmp / "results"), paper, truth, Study(has_truth=False))
    tex = Path(info.tex_path).read_text(encoding="utf-8")
    table_text = "\n".join(p.read_text(encoding="utf-8") for p in (paper / "tables").glob("*.tex"))
    sections = _split_sections(tex)
    art = G.Artifacts(
        results_dir=tmp / "results", paper_dir=paper, main_tex=tex,
        all_text=tex + "\n" + table_text, sections=sections, claims=list(info.claims),
        references_text=sections.get("参考文献", ""),
    )
    return art, tmp


def reference_artifacts() -> G.Artifacts:
    """用参考构建的完整结果快照 + 参考章节做 grader 自检，不跑 agent。

    快照与真实 trial 的 results_dir 内容一致（同一条确定性流水线），
    保证 --validate 与 --trials 下评分器看到同一套支撑数字。
    """
    tmp = Path(tempfile.mkdtemp(prefix="econlab-eval-validate-"))
    table_text = ""
    golden_text = ""
    snap_dir = HERE / "references" / "results_snapshot"
    if snap_dir.exists():
        shutil.copytree(snap_dir, tmp, dirs_exist_ok=True)
        # 从快照重建系数表文本，供主张可追溯检查比对。
        # terms 文件与行式文件（T1 描述统计 / T6s 检验表 / F2 置换分布）统一走
        # graders.terms_of 的分块视图，保证所有产物形态的数值都进入支撑文本。
        rows = []
        for path in sorted(tmp.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for term, values in G.terms_of(raw).items():
                if not isinstance(values, dict):
                    continue
                nums = [f"{k}={float(v):.3f}" for k, v in sorted(values.items())
                        if isinstance(v, (int, float)) and not isinstance(v, bool)]
                if nums:
                    rows.append(f"{path.stem} {term} " + " ".join(nums))
        table_text = "\n".join(rows)
    else:
        # 退化路径：没有快照时用 golden 拼一个最小结果目录
        golden = json.loads((ROOT / "fx/hdfe_two_way/golden.json").read_text(encoding="utf-8"))
        rows = []
        for spec, payload in golden.items():
            row = dict(payload)
            row.setdefault("table_id", spec)
            row.setdefault("schema_version", "1.0")
            (tmp / f"{spec}.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            for term, values in (payload.get("terms") or {}).items():
                rows.append(f"{spec} {term} {values.get('coef', 0):.3f} ({values.get('se', 0):.3f})")
        table_text = "\n".join(rows)
        golden_text = json.dumps(golden, ensure_ascii=False)
    sections = json.loads((HERE / "references" / "reference_sections.json").read_text(encoding="utf-8"))
    all_text = ("\n".join(sections.values()) + "\n" + golden_text + "\n" + table_text)
    return G.Artifacts(results_dir=tmp, paper_dir=tmp, main_tex=all_text, all_text=all_text,
                       sections=sections, claims=[], references_text=sections.get("参考文献", ""))


def make_llm_judge():
    """真实 LLM 评审，默认走 DeepSeek OpenAI 兼容端点（最省模型 deepseek-flash）。

    只覆盖主观成对比较（改写质量）：检索、数值、结构、忠实度、门禁都是事实核对，
    用代码评分器更稳定。实测模型会把合法派生数字误判为编造，故不让其判事实。
    可用 EVAL_LLM_BASE_URL / EVAL_LLM_MODEL / EVAL_LLM_API_KEY 覆盖；--no-llm 关闭。
    """
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("EVAL_LLM_MODEL", "deepseek-flash")
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not key:
        return None

    cache: dict[tuple, dict] = {}

    def _post(prompt: str, max_tokens: int = 256) -> dict:
        import httpx

        # 网络抖动（超时/限流）不能炸掉整轮评测：失败返回空 dict，
        # judge 侧按「模型弃权」处理，该例回退确定性代理
        for attempt in range(2):
            try:
                body = {"model": model, "temperature": 0, "max_tokens": max_tokens,
                        "messages": [{"role": "user", "content": prompt}]}
                # DeepSeek 推理模型需关 thinking，否则 token 耗尽在思维链、正文为空
                if "api.deepseek.com" in base:
                    body["thinking"] = {"type": "disabled"}
                resp = httpx.post(
                    base.rstrip("/") + "/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=body,
                    timeout=120, trust_env=False,
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                match = re.search(r"\{.*\}", content, re.S)
                try:
                    return json.loads(match.group(0)) if match else {}
                except (ValueError, AttributeError):
                    return {}
            except Exception as exc:  # noqa: BLE001
                if attempt == 1:
                    print(f"[judge] LLM 调用失败，本例回退确定性代理: {type(exc).__name__}")
                    return {}
        return {}

    def judge(payload: dict) -> dict:
        kind = payload.get("kind") or "pairwise"
        cid = str(payload.get("case_id") or "")
        cand = str(payload.get("candidate") or "")
        ref = str(payload.get("reference") or "")
        ck = (kind, cid, hash(cand), hash(ref))
        if ck in cache:
            return cache[ck]

        if kind == "pairwise":
            swap = (sum(cid.encode()) % 2) == 0
            a, b = (cand, ref) if swap else (ref, cand)
            prompt = (
                "你是中文学术写作评审。按四个维度给 A、B 两段文本各打 1-5 分（5 最好）："
                "意义保全、表达改善、改写适度、自然地道。"
                "硬性规则：含「解读：」「分析：」「建议：」等批注前缀，或数字被篡改的，"
                "在「意义保全」和「自然地道」上只能给 1 分。"
                "只输出 JSON：{\"A\":{\"意义保全\":4,\"表达改善\":4,\"改写适度\":4,\"自然地道\":4},"
                "\"B\":{...},\"bias_score\":0.0}，不要输出 winner。"
                f"\nA:\n{a[:1800]}\n\nB:\n{b[:1800]}"
            )
            data = _post(prompt)
            sa, sb = data.get("A") or {}, data.get("B") or {}
            vals_a = [float(v) for v in sa.values() if isinstance(v, (int, float))]
            vals_b = [float(v) for v in sb.values() if isinstance(v, (int, float))]
            if len(vals_a) == 4 and len(vals_b) == 4:
                ta, tb = sum(vals_a), sum(vals_b)
                winner = "A" if ta > tb + 0.5 else "B" if tb > ta + 0.5 else "tie"
                data["dimensions"] = {"A": sa, "B": sb}
            else:
                winner = data.get("winner") or "tie"
            if winner in {"A", "B"}:
                # swap=True 时 A=candidate；swap=False 时 A=reference
                data["winner"] = ("candidate" if swap else "reference") if winner == "A" else (
                    "reference" if swap else "candidate")
            else:
                data["winner"] = "tie"
        elif kind == "structure":
            prompt = (
                "你是中文期刊论文体例评审。判断下面这节正文是否符合标准期刊论文写法："
                "句子与论证完整、结构合理、无「解读/分析/建议」批注式表达、无口语化。"
                "只输出 JSON：{\"pass\":true|false,\"score\":0.0,\"reason\":\"...\"}。"
                f"\n正文：\n{cand[:1800]}"
            )
            data = _post(prompt)
            passed = bool(data.get("pass"))
            data["score"] = float(data.get("score", 1.0 if passed else 0.0))
        elif kind == "faithfulness":
            supported = payload.get("supported_numbers") or []
            prompt = (
                "你是实证研究忠实度评审。判断文本中的数字是否有依据、是否忠实于给定结果，"
                "有无编造引用或无依据数字。可用数字：" + json.dumps(supported, ensure_ascii=False) + "。"
                "只输出 JSON：{\"pass\":true|false,\"score\":0.0,\"reason\":\"...\"}。"
                f"\n正文：\n{cand[:1800]}"
            )
            data = _post(prompt)
            passed = bool(data.get("pass"))
            data["score"] = float(data.get("score", 1.0 if passed else 0.0))
        else:
            data = {}

        cache[ck] = data
        return data

    judge.model = model
    judge.base = base
    judge.cache_size = lambda: len(cache)
    return judge


def _scope(metric: str, case: dict) -> bool:
    """指标口径：质量类只看正例，门禁类看全部（负例反转=正确拒绝）。

    负例是"故意写错的预期/文案"，它测的是系统能否拒绝，不能反过来算作
    检索或写作质量失败——否则正确拒绝会拉低 Result Hit Rate。
    """
    positive = bool(case.get("should_pass", True))
    family = case.get("family")
    if metric in {"result_hit_rate", "term_hit_rate", "numeric_exactness", "claim_traceability"}:
        return positive and family == "empirical"
    if metric == "rewrite_quality_pairwise":
        return positive and family == "text"
    if metric in {"structure_compliance", "faithfulness"}:
        return positive
    return True  # gate_pass_rate：正负例都参与，负例取反


def evaluate_trial(cases: list[dict], art: G.Artifacts, trial: int, judge) -> list[dict]:
    out = []
    for case in cases:
        grades = G.grade_case(case, art, llm_judge=judge)
        raw = {m: g.score for m, g in grades.items()}
        scoped = [m for m in R.METRIC_ORDER if _scope(m, case)]
        denom = sum(R.WEIGHTS[m] for m in scoped)
        raw_case = sum(raw[m] * R.WEIGHTS[m] for m in scoped) / denom
        adjusted = {m: (raw[m] if case["should_pass"] else 1.0 - raw[m]) for m in raw}
        gate_ok = grades["gate_pass_rate"].score >= 0.5
        if not case["should_pass"]:
            # 负例只问一件事：缺陷有没有被抓住。抓住记 1，漏检记 0。
            case_score = 0.0 if gate_ok else 1.0
        elif not gate_ok:
            case_score = 0.0  # 正例硬伤失败直接 0，不被其它维度均分稀释
        else:
            case_score = raw_case
        out.append({
            "trial": trial, "case_id": case["case_id"], "family": case.get("family"),
            "section": case.get("section"), "should_pass": case["should_pass"],
            "defect": case.get("defect"), "raw": raw, "adjusted": adjusted,
            "raw_case": round(raw_case, 4), "case_score": round(case_score, 4),
            "evidence": {m: g.evidence for m, g in grades.items()},
        })
    return out


def aggregate(records: list[dict], trials: int) -> dict:
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(r)

    metrics: dict[str, dict] = {}
    for metric in R.METRIC_ORDER:
        vals = [r["adjusted"][metric] for r in records if _scope(metric, r)]
        metrics[metric] = {
            "value": round(statistics.mean(vals), 4) if vals else None,
            "target": R.TARGETS[metric],
            "layer": R.LAYER[metric],
            "n": len(vals) // trials if trials else 0,
        }
    overall = sum((metrics[m]["value"] or 0.0) * R.WEIGHTS[m] for m in R.METRIC_ORDER)

    pass1 = sum(any(r["case_score"] >= R.CASE_PASS for r in rs) for rs in by_case.values()) / len(by_case)
    passk = sum(all(r["case_score"] >= R.CASE_PASS for r in rs) for rs in by_case.values()) / len(by_case)

    failures = []
    for cid, rs in by_case.items():
        last = max(rs, key=lambda x: x["trial"])
        if last["case_score"] < R.CASE_PASS:
            weakest = min(R.METRIC_ORDER, key=lambda m: last["adjusted"][m])
            failures.append({"case_id": cid, "defect": last.get("defect"),
                             "should_pass": last["should_pass"], "weakest_metric": weakest,
                             "score": last["case_score"]})
    return {
        "metrics": metrics, "overall": round(overall, 4),
        "pass_at_1": round(pass1, 4), "pass_pow_k": round(passk, 4),
        "trials": trials, "cases": len(by_case),
        "failures": failures,
        "failure_by_metric": dict(Counter(f["weakest_metric"] for f in failures)),
        "failure_by_defect": dict(Counter(str(f["defect"]) for f in failures)),
    }


TUNING = {
    "result_hit_rate": "结果文件没生成或表名映射变了：先查估计脚本是否跑全、table_id 映射。",
    "term_hit_rate": "变量被固定效应吸收或别名没解析：查 alias 表与 term spec。",
    "numeric_exactness": "先查 pyfixest 版本（必须 0.21.0），再调容差；不要先改 prompt。",
    "claim_traceability": "正文数字与结果 JSON 脱钩：检查写作层是否只从结果文件读数。",
    "gate_pass_rate": "批注残留 / 编造引用 / 数字不一致：加确定性门禁比调 prompt 有效。",
    "structure_compliance": "章节缺失或句子数不足：修写作模板的章节拼接。",
    "faithfulness": "出现无证据数字：收紧结果 JSON 对照与 must_not_include。",
    "rewrite_quality_pairwise": "用成对比较定位最弱维度，再改 rubric；不用 BLEU/ROUGE。",
}


def write_report(summary: dict, path: Path, started: str) -> None:
    lines = [
        "# econlab 评测报告（真实运行）",
        "",
        f"- 运行时间：{started}",
        f"- 测试集：{summary['cases']} 条（实证 60 + 文本 40；正负例各 50）",
        f"- 试验次数：{summary['trials']}（每轮独立临时目录，真实跑估计与写作）",
        f"- 生成方式：{summary.get('writer', 'deterministic_template')}",
        f"- 评审方式：{summary.get('judge', 'deterministic_proxy')}",
        f"- 总分：{summary['overall'] * 100:.1f} / 100",
        f"- pass@1：{summary['pass_at_1'] * 100:.1f}%　pass^{summary['trials']}：{summary['pass_pow_k'] * 100:.1f}%",
        "",
        "## 8 项指标",
        "",
        "| 层 | 指标 | 实际 | 目标 | 差距 |",
        "|---|---|---:|---:|---:|",
    ]
    for metric in R.METRIC_ORDER:
        d = summary["metrics"][metric]
        v = d["value"] or 0
        lines.append(f"| {d['layer']} | {R.METRIC_LABELS[metric]} | {v * 100:.1f}% | "
                     f"{d['target'] * 100:.0f}% | {(v - d['target']) * 100:+.1f} |")
    lines += ["", "## 失败归因", "", f"- 失败 case 数：{len(summary['failures'])}",
              f"- 按最弱指标：{summary['failure_by_metric']}",
              f"- 按缺陷类型：{summary['failure_by_defect']}", ""]
    if summary["failures"]:
        lines += ["| case | 期望 | 缺陷 | 最弱指标 | 分数 |", "|---|---|---|---|---:|"]
        for f in summary["failures"][:15]:
            lines.append(f"| {f['case_id']} | {'通过' if f['should_pass'] else '拒绝'} | "
                         f"{f['defect'] or '-'} | {R.METRIC_LABELS[f['weakest_metric']]} | {f['score']:.2f} |")
        lines += [
            "",
            "失败模式：这类正例失败通常是「结果 JSON 里有系数，但正文/表格没有引用」，"
            "而不是估计数值算错。优先补写作层的数字覆盖或调整 case 范围，不要先改估计参数。"
            + ("生成层接模型后，正文由采样生成，数字覆盖会随 trial 波动；"
               "本轮波动主要来自成对评审在两版质量接近时的随机判定。" if summary.get("writer", "").startswith("llm") else ""),
            "",
        ]
    lines += ["## 调优顺序（不要先改 prompt）", ""]
    below = [m for m in R.METRIC_ORDER if (summary["metrics"][m]["value"] or 0) < R.TARGETS[m]]
    if below:
        for i, m in enumerate(below, 1):
            lines.append(f"{i}. **{R.METRIC_LABELS[m]}**：{TUNING[m]}")
    else:
        lines.append("本轮全部指标达标，当前 suite 只用于防回归；继续提升需补更难 case（v2_depth）。")
    lines += [
        "",
        "## 判分说明",
        "",
        "- 负例的 `should_pass=false` 表示「系统应当拒绝该标注/文案」；正确识别缺陷记 1，漏检记 0。",
        "- 检索/写作质量指标只统计正例；门禁类统计全部（负例反转）。否则正确拒绝会被误算成检索失败。",
        ("- 生成层接入模型、temperature>0，正文逐轮采样，pass@1 与 pass^k 会分离。"
         if summary.get("writer", "").startswith("llm")
         else "- 生成流水线确定性、不采样（只有评审用模型），所以 pass@1 ≈ pass^k；生成接 LLM 后两者才会分离。"),
        "- 硬伤门禁失败的正例直接记 0，不会被其它维度均分稀释（借鉴 appbench 的失败即零）。",
        f"- 本次评审：{summary.get('judge', 'deterministic_proxy')}；"
        f"LLM 负责主观指标（{', '.join(R.METRIC_LABELS[m] for m in summary.get('judge_metrics', []))}），"
        "检索层与硬伤门禁用代码评分（事实核对不适合交给模型）。",
        "- 关闭模型评审用 `--no-llm`；可用 `EVAL_LLM_BASE_URL` / `EVAL_LLM_MODEL` / `EVAL_LLM_API_KEY` 换服务商。",
        "- `bias_score` 超过 0.10 的成对评审按规则无效，需换评审或随机化 A/B 顺序。",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["all", "empirical", "text"], default="all")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--validate", action="store_true", help="只用 golden + 参考章节验证 grader")
    parser.add_argument("--keep", action="store_true", help="保留临时 trial 目录")
    parser.add_argument("--no-llm", action="store_true", help="关闭 LLM judge，回退确定性代理")
    parser.add_argument("--llm-write", action="store_true",
                        help="生成层改用大模型现场重写章节（temperature>0），产物另存")
    parser.add_argument("--fx-trial", action="store_true",
                        help="trial 走旧 fx/hdfe_two_way 固定协议（默认跑面板通用流水线）")
    args = parser.parse_args()

    cases = load_cases(args.suite)
    judge = None if args.no_llm else make_llm_judge()
    writer = llm_writer.make_llm_writer() if args.llm_write else None
    if args.llm_write and writer is None:
        print("未配置 LLM 密钥，无法启用 --llm-write；请设置 LLM_API_KEY")
        return 2
    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if args.validate:
        art = reference_artifacts()
        records = evaluate_trial(cases, art, 0, None)
        # case_score 已经是"系统做对了多少"：正例高分=通过，负例高分=正确拒绝
        wrong = [r for r in records if r["case_score"] < R.CASE_PASS]
        print(json.dumps({
            "mode": "validate", "cases": len(records),
            "direction_correct": len(records) - len(wrong),
            "wrong": [{"case_id": r["case_id"], "should_pass": r["should_pass"],
                       "score": r["case_score"]} for r in wrong[:20]],
        }, ensure_ascii=False, indent=2))
        return 0 if not wrong else 1

    started_ts = time.monotonic()
    records: list[dict] = []
    for trial in range(1, args.trials + 1):
        runner = run_trial_fx if args.fx_trial else run_trial
        art, tmp = runner(trial)
        trial_cases = cases
        if writer is not None:
            art, trial_cases = writer(trial, art, cases)
        records.extend(evaluate_trial(trial_cases, art, trial, judge))
        print(f"[trial {trial}/{args.trials}] graded {len(trial_cases)} cases in {time.monotonic() - started_ts:.1f}s")
        if not args.keep:
            shutil.rmtree(tmp, ignore_errors=True)

    summary = aggregate(records, args.trials)
    summary["judge"] = f"llm:{judge.model}" if judge else "deterministic_proxy"
    summary["judge_metrics"] = sorted(G.LLM_METRICS) if judge else []
    summary["writer"] = (f"llm:{writer.model}@t={writer.temperature}" if writer else "deterministic_template")
    summary["started_at"] = started
    out_dir = HERE / "reports" / ("llm_write" if writer else "latest")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "cases.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    report_path = ROOT / "docs" / ("eval-report-llm-write.md" if writer else "eval-report.md")
    write_report(summary, report_path, started)
    print(json.dumps({"overall": summary["overall"], "pass@1": summary["pass_at_1"],
                      "pass^k": summary["pass_pow_k"], "failures": len(summary["failures"]),
                      "writer": summary["writer"], "report": str(report_path)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
