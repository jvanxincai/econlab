"""results/*.json -> 单模块速览数据（不编译 PDF / 不出 do 文件）。

组件化后"只做异质性"这类请求不该等 LaTeX 编译十几页论文。本脚本把
本次估计直接整理成前端能画的表 + 系数图 + 分析文字，附带执行回执。

设计原则与 build_paper.py 一致：所有数字来自 results/*.json，脚本自身
不含任何数值常量；某个组件没跑出来就留空并记原因，绝不补一个近似值。

用法：
    python build_snapshot.py --results <dir> --out <snapshot.json> [--components C1,C3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.orchestrator import COMPONENTS, by_table  # noqa: E402


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _fmt(v, digits: int = 3) -> str:
    if v is None:
        return ""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{digits}f}"


def _star(p) -> str:
    try:
        p = float(p)
    except (TypeError, ValueError):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""


def _estimate_rows(results: Path, prefix: str, plan_items: list[dict]) -> list[dict]:
    """把 T2/T3/T4/T6 的列读成表：一行一个系数，一列一个设定。"""
    rows: list[dict] = []
    seen: set[str] = set()
    labels: dict[str, str] = {}
    for item in plan_items:
        col = item.get("col")
        if col:
            labels[col] = item.get("label") or col
    for item in plan_items:
        col = item.get("col")
        if not col:
            continue
        payload = _read(results / f"{prefix}_{col}.json")
        for term, info in (payload.get("terms") or {}).items():
            if not isinstance(info, dict):
                continue
            key = (term, col)
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "term": term,
                "term_label": labels.get(term) or term,
                "col": col,
                "col_label": item.get("label") or col,
                "group": item.get("group"),
                "coef": info.get("coef"),
                "se": info.get("se"),
                "p": info.get("p"),
                "display": _fmt(info.get("coef")) + _star(info.get("p")),
                "se_display": "(" + _fmt(info.get("se")) + ")",
                "n": payload.get("n"),
            })
    return rows


def _coefplot(rows: list[dict], term: str = "key") -> dict:
    """系数图：每个设定的核心变量系数 + 95% CI，来自同一批 rows。"""
    pts = []
    for r in rows:
        if r["term"] != term or r["coef"] is None:
            continue
        se = r.get("se")
        if se is None:
            continue
        pts.append({
            "label": r["col_label"],
            "coef": r["coef"],
            "lo": r["coef"] - 1.96 * se,
            "hi": r["coef"] + 1.96 * se,
            "group": r.get("group"),
        })
    return {"points": pts, "term": term}


def _analysis(component: str, plan: dict, rows: list[dict]) -> str:
    """由本次实际结果生成一句分析文字；没有数就说明没有，不编。"""
    if not rows:
        return "本次该组件没有可用的估计结果。"
    coefs = [r["coef"] for r in rows if r["coef"] is not None]
    if not coefs:
        return "本次该组件产出了表格，但没有可比较的系数。"
    lo, hi = min(coefs), max(coefs)
    positive = sum(1 for c in coefs if c > 0)
    sign = "均为正" if positive == len(coefs) else "均为负" if positive == 0 else "正负不一"
    head = f"本次共 {len(rows)} 个系数，取值区间 [{_fmt(lo)}, {_fmt(hi)}]，方向{sign}。"
    if component == "C3":
        groups = list(dict.fromkeys(r["group"] for r in rows if r.get("group")))
        if groups:
            head += "分组为 " + "、".join(str(g) for g in groups) + "。"
    if component == "C1":
        head += "主设定以带固定效应并按设计聚类的那一列为参照。"
    return head


def build(results_dir: Path, components: list[str] | None = None) -> dict:
    results = Path(results_dir)
    plan = _read(results / "_plan.json")
    comp = _read(results / "components.json")
    active = components or comp.get("ran") or list(COMPONENTS)

    tables: list[dict] = []
    charts: list[dict] = []
    notes: list[dict] = []
    for cid in active:
        if cid not in COMPONENTS:
            continue
        meta = COMPONENTS[cid]
        part_rows: list[dict] = []
        for t in meta.tables:
            if t == "T1":
                continue  # 描述统计是原始表格，无系数 rows
            if t == "T8":
                ev = plan.get("t8") or {}
                terms = ev.get("terms") or []
                if terms:
                    tables.append({
                        "component": cid, "table_id": "T8", "title": "事件研究动态效应",
                        "columns": ["k", "coef", "se"],
                        "rows": [{"k": x.get("k"), "coef": _fmt(x.get("coef")),
                                  "se": _fmt(x.get("se"))} for x in terms],
                    })
                continue
            key = {"T2": "t2", "T3": "t3", "T4": "t4", "T6": "t6", "T7": "t7", "T9": "t9"}.get(t)
            items = plan.get(key) or [] if key else []
            rows = _estimate_rows(results, t, items) if items else []
            part_rows.extend(rows)
            if rows:
                tables.append({
                    "component": cid, "table_id": t, "title": meta.name,
                    "columns": ["变量", "系数", "标准误"],
                    "rows": [{"变量": r["term_label"], "系数": r["display"],
                              "标准误": r["se_display"], "_col": r["col_label"]} for r in rows],
                })
        if part_rows:
            chart = _coefplot(part_rows)
            if chart["points"]:
                charts.append({"component": cid, "type": "coefplot", "title": meta.name + " · 系数", "data": chart})
        notes.append({
            "component": cid, "name": meta.name, "table_ids": list(meta.tables),
            "analysis": _analysis(cid, plan, part_rows),
        })
    return {
        "tables": tables,
        "charts": charts,
        "notes": notes,
        "execution": {
            "requested": comp.get("requested") or active,
            "ran": comp.get("ran") or active,
            "skipped": comp.get("skipped") or [],
        },
        "main_col": plan.get("main_col"),
        "n_obs": next((_read(r).get("n") for r in results.glob("T2_*.json") if _read(r).get("n")), None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--components", default=None)
    args = ap.parse_args()
    comps = [c.strip() for c in args.components.split(",") if c.strip()] if args.components else None
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = build(Path(args.results), comps)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[snapshot] {out} tables={len(data['tables'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
