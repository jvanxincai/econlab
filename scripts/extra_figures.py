"""按需为已完成的 run 补两张「按论证任务选图」的图：F4 分箱散点、F5 规格曲线。

不重跑估计、不改正文，只在 paper/figures/ 落盘 PNG 并写 analysis.txt；
pipeline 的 manifest 会自动把它们收进「图形」列表（F4/F5 是可选图，缺则不显示）。

用法（分析环境，含 pandas/matplotlib）：
    .venv-analysis/Scripts/python.exe scripts/extra_figures.py --run runs/<id>

只读现成数据：分箱散点读 data/panel.csv（与表格同源），规格曲线读 results/*.json。
任一张图数据不足会打印跳过原因，不影响另一张，也不改动论文其它部分。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.report.figures import binscatter, spec_curve  # noqa: E402


def _specs_from_plan(plan: dict) -> list[tuple[str, str]]:
    """按由简到繁的顺序收集设定，与原 coefplot 的筛选口径一致。"""
    specs: list[tuple[str, str]] = []
    for item in plan.get("t2") or []:
        specs.append((f"T2_{item['col']}", "基准 " + item["label"]))
    for item in plan.get("t4") or []:
        if item.get("kind") in {"alt", "replace_key"}:
            continue  # 换了量级的列不画在同一根轴上
        specs.append((f"T4_{item['col']}", "稳健 " + item["label"]))
    return specs


def main() -> int:
    ap = argparse.ArgumentParser(description="为已完成的 run 补画 F4/F5 可选图")
    ap.add_argument("--run", required=True, help="run 目录，如 runs/20261214-205511")
    args = ap.parse_args()

    run = Path(args.run)
    results = run / "results"
    figs = run / "paper" / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    plan = json.loads((results / "_plan.json").read_text(encoding="utf-8")) if (results / "_plan.json").exists() else {}

    # F4 分箱散点：核心解释变量 -> 因变量，残差化控制变量
    panel = run / "data" / "panel.csv"
    x = (plan.get("key") or [None])[0]
    y = plan.get("outcome")
    if panel.exists() and x and y:
        try:
            meta = binscatter(panel, figs / "F4.png", x=x, y=y,
                              controls=plan.get("controls") or [])
            (figs / "F4.analysis.txt").write_text(
                f"分箱散点把 {x} 按分位数分 {meta['n_bins']} 箱，控制 "
                f"{'、'.join(meta['controls']) or '无'} 后，箱均值的拟合斜率为 {meta['slope']:.3f}。"
                "先看清关系形态，再判断线性设定是否合适。",
                encoding="utf-8")
            print(f"[extra_figures] F4 分箱散点 OK：{meta['n']} 观测 / {meta['n_bins']} 箱 / 斜率 {meta['slope']:.3f}")
        except ValueError as exc:
            print(f"[extra_figures] F4 跳过：{exc}")
    else:
        print("[extra_figures] F4 跳过：缺 panel.csv 或设计里的 key/outcome")

    # F5 规格曲线：同一核心系数在一串设定下的稳定性
    specs = _specs_from_plan(plan)
    if len(specs) >= 2:
        try:
            meta = spec_curve(results, figs / "F5.png", specs)
            (figs / "F5.analysis.txt").write_text(
                f"规格曲线把核心系数在 {meta['n_specs']} 个设定下的估计按大小排序并带 95% 置信区间，"
                "用来看结论是集中在一个窄区间，还是随设定大幅摆动。",
                encoding="utf-8")
            print(f"[extra_figures] F5 规格曲线 OK：{meta['n_specs']} 个设定")
        except ValueError as exc:
            print(f"[extra_figures] F5 跳过：{exc}")
    else:
        print("[extra_figures] F5 跳过：设定少于 2 个")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
