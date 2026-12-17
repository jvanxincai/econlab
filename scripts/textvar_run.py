"""把"文本即变量"接进一个已完成的 run：文本分析结果 → 数值变量 → 回归表 T10。

用法（在项目根目录，用分析环境运行）：:

    .venv-analysis/Scripts/python.exe scripts/textvar_run.py \
        --run runs/20261214-205511 \
        --analysis "D:/.../analysis_results.json" \
        --exposure soe

做三件事，全部 opt-in，不改主估计、不动既有表：

1. 读 run 的 ``data/panel.csv``，把文本 JSON 的年度变量按 year 左接进来；
2. 检测年度变量是否被年份固定效应吸收；若吸收，自动用 ``--exposure`` 指定的
   企业层面变量构造交互项（EPU 文献的标准做法），使文本变量可识别；
3. 回归 ``y ~ key + controls + 文本变量 | FE``，经 SDK 发出 ``results/T10.json``
   ——manifest 会自动收录、网页「结果」区可溯源；并落盘增强面板与变量定义表。

设计上的克制：只跑一列（带文本变量的主设定），不重跑整条链；不写进论文正文，
避免在没有写作文案前把新数字塞进 LaTeX 造成保真门禁失败。它是"文本变量能不能
进入回归"的可验证证据，而不是一份完整论文。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab import textvar  # noqa: E402
from econlab.sdk import emit_estimate  # noqa: E402


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick(df: pd.DataFrame, preferred: list[str], role: str) -> str | None:
    for c in preferred:
        if c in df.columns:
            return c
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="文本分析结果 → 面板变量 → 回归表 T10")
    ap.add_argument("--run", required=True, help="已完成的 run 目录")
    ap.add_argument("--analysis", required=True, help="文本分析结果 JSON（形如 analysis_results.json）")
    ap.add_argument("--exposure", default=None,
                    help="企业层面暴露度列（如 soe/lnsize）。被年份FE吸收时用它构造交互项；缺省自动挑一个 0/1 列")
    ap.add_argument("--var", default="tvf_epu", help="要进入回归的年度文本变量（默认 tvf_epu）")
    ap.add_argument("--fill", type=float, default=0.0, help="JSON 未覆盖年份的填充值（默认 0）")
    args = ap.parse_args(argv)

    run = Path(args.run)
    panel_path = run / "data" / "panel.csv"
    config = _read_json(run / "config.json") if (run / "config.json").exists() else {}
    design = config.get("design") or {}
    if not panel_path.exists():
        print(f"[textvar] 缺少分析面板 {panel_path}")
        return 2

    # ---- 1. 文本变量 + 合并 ------------------------------------------------
    year_vars = textvar.from_analysis_result(Path(args.analysis))
    panel = pd.read_csv(panel_path)
    enriched, added = textvar.merge_year_variables(panel, year_vars, fill=args.fill)
    print(f"[textvar] 新增年度变量：{added}")

    if args.var not in enriched.columns:
        print(f"[textvar] 变量 {args.var} 不在文本变量里")
        return 2

    # ---- 2. FE 吸收检测 + 交互项 -------------------------------------------
    fe = [c for c in (design.get("fe") or []) if c in enriched.columns]
    warned = textvar.check_absorption(enriched, [args.var], fe)
    regressor = args.var
    if warned:
        exposure = args.exposure
        if not exposure:
            # 自动挑一个 0/1 企业层面变量，避免交互项退化成"又一个年份变量"。
            candidates = [c for c in ("soe", "state") if c in enriched.columns]
            if not candidates:
                for c in enriched.columns:
                    if c.startswith(("tvf_", "y", "k")):
                        continue
                    if enriched[c].dropna().nunique() <= 2:
                        candidates.append(c)
                        break
            exposure = candidates[0] if candidates else None
        if not exposure:
            print(f"[textvar] {args.var} 会被年份FE吸收，且找不到企业层面暴露度列；无法构造交互项")
            return 2
        enriched, regressor = textvar.add_exposure_interaction(enriched, args.var, exposure)
        print(f"[textvar] {list(warned.values())[0]} → 改用交互项 {regressor}")

    # ---- 3. 回归 + SDK 发结果 ---------------------------------------------
    y = design.get("outcome")
    key = (design.get("key") or [None])[0]
    controls = [c for c in (design.get("controls") or []) if c in enriched.columns]
    if not y or y not in enriched.columns or not key or key not in enriched.columns:
        print(f"[textvar] 设计里的因变量/核心变量不在面板中：y={y}, key={key}")
        return 2

    rhs = [key, *controls, regressor]
    rhs = [c for c in rhs if c != regressor or c in enriched.columns]
    fml = f"{y} ~ " + " + ".join(rhs)
    cluster = design.get("cluster") if design.get("cluster") in enriched.columns else None
    kwargs = {"data": enriched, "vcov": {"CRV1": cluster} if cluster else "HC1"}
    if fe:
        fml += " | " + " + ".join(fe)
    try:
        model = pf.feols(fml, **kwargs)
    except Exception as exc:  # noqa: BLE001
        print(f"[textvar] 回归失败：{fml} -> {str(exc)[:200]}")
        return 2

    results_dir = run / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ECONLAB_RESULT_DIR"] = str(results_dir)
    terms = [
        {"term_id": "key", "label_zh": key, "match": {"exact": key}},
        {"term_id": "textvar", "label_zh": regressor, "match": {"exact": regressor}},
    ]
    payload = emit_estimate(
        "T10", model, terms, spec_id="textvar",
        extra={
            "formula": fml,
            "source": "textvar",
            "year_variable": args.var,
            "regressor": regressor,
            "absorbed": bool(warned),
            "exposure": (None if not warned else regressor.split("_x_")[-1]),
            "analysis_json": str(args.analysis),
            "new_columns": added,
        },
    )

    # ---- 4. 落盘增强面板 + 变量定义表 --------------------------------------
    out_panel = run / "data" / "panel_textvar.csv"
    enriched.to_csv(out_panel, index=False)
    defs = textvar.to_panel(year_vars)
    defs.to_csv(run / "results" / "textvar_definitions.csv", index=False, encoding="utf-8-sig")
    meta = {
        "year_variable": args.var,
        "regressor": regressor,
        "absorbed_by_year_fe": bool(warned),
        "warning": next(iter(warned.values()), None),
        "new_columns": added,
        "n_years": int(year_vars["year"].nunique()),
        "table": "T10",
        "formula": fml,
        "table_sha": payload.get("content_sha256"),
        "enriched_panel": "data/panel_textvar.csv",
        "definitions": "results/textvar_definitions.csv",
    }
    (run / "results" / "textvar_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    tv_coef = payload["terms"]["textvar"]["coef"]
    print(f"[textvar] 完成：T10 文本变量系数 {tv_coef:.5f}，"
          f"增强面板 {out_panel.relative_to(run)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
