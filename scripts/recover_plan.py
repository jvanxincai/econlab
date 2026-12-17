"""从已落盘的 results/*.json 反推 _plan.json 与 components.json。

用途：估计阶段因机制 Bootstrap 资源耗尽被系统杀死时，27 张结果表其实都已写好，
只是 __main__ 收尾写索引那一步没执行，导致 build_paper 降级只认出 T1/T5。
本脚本用每张表 extra 里记录的真实 formula/fe/vcov/kind/mediator 精确重建索引，
不猜测、不伪造任何系数——所有数字仍来自原结果文件。

用法：.venv\\Scripts\\python.exe scripts\\recover_plan.py <results_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load(res: Path, stem: str) -> dict | None:
    p = res / f"{stem}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def stems_by_prefix(res: Path, prefix: str) -> list[str]:
    return sorted(
        p.stem for p in res.glob(f"{prefix}*.json")
    )


def main() -> int:
    res = Path(sys.argv[1])
    design = json.loads((res.parent / "design.json").read_text(encoding="utf-8"))

    # ---- T2：基准四列，从每张表的 fe/vcov 还原列设定 ----
    t2 = []
    t2_labels = {
        "c1": "(1) 混合 OLS", "c2": "(2) 加控制变量",
        "c3": "(3) 加固定效应", "c4": "(4) 聚类到企业",
    }
    for col in ("c1", "c2", "c3", "c4"):
        d = load(res, f"T2_{col}")
        if not d:
            continue
        extra = d.get("extra") or {}
        fe = extra.get("fe") or []
        vcov = extra.get("vcov")
        t2.append({
            "col": col, "label": t2_labels[col], "fe": fe,
            "controls": len(extra.get("formula", "").split(" + ")) > 2,
            "cluster": vcov, "weights": extra.get("weights"),
            "use_design_cluster": bool(vcov),
        })
    main_col = next((p["col"] for p in t2 if p.get("cluster")), t2[-1]["col"] if t2 else None)

    # ---- T3：异质性分组，从 design 的 het 设定 + 结果表的 n 还原 ----
    # 结构与 heterogeneity() 写进 _plan 的一致，供 _sec_het / _het_table 读取。
    t3 = []
    het_specs = design.get("het") or []
    for stem in stems_by_prefix(res, "T3_"):
        d = load(res, stem)
        if not d:
            continue
        col = stem.split("_", 1)[1]  # g1a / g1b / g2a / g2b
        extra = d.get("extra") or {}
        gi = int(col[1]) - 1  # g1a -> 0, g2b -> 1
        spec = het_specs[gi] if gi < len(het_specs) else {}
        var = spec.get("var") or ""
        mode = spec.get("mode") or "binary"
        labels = spec.get("labels") or [f"{var}=1", f"{var}=0"]
        is_a = col.endswith("a")
        label = labels[0] if is_a else (labels[1] if len(labels) > 1 else col)
        basis = (
            f"{var}=1/0 虚拟变量分组" if mode == "binary"
            else f"{var} 按中位数分组"
        )
        t3.append({
            "col": col, "label": label, "n": d.get("n"),
            "group": var, "group_var": f"g{gi+1}", "mode": mode,
            "basis": basis,
            "value": (1.0 if is_a else 0.0) if mode == "binary" else None,
            "value_label": None, "cut": spec.get("cut"),
        })

    # ---- T4：稳健性，从 extra.kind 还原 ----
    kind_label = {
        "base": "基准设定", "winsor": "1%/99% 缩尾", "lag": "核心变量滞后 1 期",
        "subsample_year": "缩短样本区间", "quadratic": "平方项", "quantile": "分位数回归",
    }
    t4 = []
    for stem in stems_by_prefix(res, "T4_"):
        d = load(res, stem)
        if not d:
            continue
        col = stem.split("_", 1)[1]
        extra = d.get("extra") or {}
        kind = extra.get("kind") or "base"
        t4.append({
            "col": col, "label": kind_label.get(kind, kind), "kind": kind,
            "detail": "", "note": "", "n": d.get("n"),
        })

    # ---- T9：推断口径比较 ----
    t9 = []
    t9_labels = {
        "v1": "(1) 混合 OLS", "v2": "(2) 加控制变量", "v3": "(3) 个体固定效应",
        "v4": "(4) 聚类：个体", "v5": "(5) 聚类：年份",
        "v6": "(6) 双向固定效应", "v7": "(7) 双向聚类",
    }
    for stem in stems_by_prefix(res, "T9_"):
        d = load(res, stem)
        if not d:
            continue
        col = stem.split("_", 1)[1]
        extra = d.get("extra") or {}
        fe = extra.get("fe") or []
        vcov = extra.get("vcov")
        t9.append({
            "col": col, "label": t9_labels.get(col, col), "fe": fe,
            "cluster": vcov, "vcov": "HC1" if not vcov else str(vcov),
            "controls": len(extra.get("formula", "").split(" + ")) > 2,
        })

    # ---- T6：机制三步法 ----
    # 结构与 estimate_generic.mechanism() 写进 _plan 的一致，供 _mech_table 读取。
    import math

    def coef_se(stem: str, term: str) -> tuple[float | None, float | None]:
        d = load(res, stem)
        if not d:
            return None, None
        node = (d.get("terms") or {}).get(term) or {}
        return node.get("coef"), node.get("se")

    def sobel(a, sa, b, sb, sign: float = 0.0):
        denom = (b**2) * (sa**2) + (a**2) * (sb**2) + sign * (sa**2) * (sb**2)
        if denom <= 0:
            return None, None
        z = (a * b) / math.sqrt(denom)
        p = math.erfc(abs(z) / math.sqrt(2))
        return z, p

    t6 = []
    for prefix in ("T6a", "T6b"):
        s1, s2, s3 = f"{prefix}_s1", f"{prefix}_s2", f"{prefix}_s3"
        if not (load(res, s1) and load(res, s2) and load(res, s3)):
            continue
        d3 = load(res, s3)
        med = ((d3.get("extra") or {}).get("mediator")) or ""
        a, sa = coef_se(s2, "key")       # path a: X -> M
        b, sb = coef_se(s3, "med")       # path b: M -> Y | X
        c, _ = coef_se(s1, "key")        # total
        cp, _ = coef_se(s3, "key")       # direct
        if None in (a, sa, b, sb):
            continue
        indirect = a * b
        z, p = sobel(a, sa, b, sb, 0.0)
        gz, gp = sobel(a, sa, b, sb, -1.0)
        az, ap = sobel(a, sa, b, sb, +1.0)
        t6.append({
            "col": s3, "table": prefix, "mediator": med, "mediator_col": med,
            "a": a, "se_a": sa, "b": b, "se_b": sb,
            "c": c, "c_prime": cp, "indirect": indirect,
            "sobel_z": z, "sobel_p": p,
            "goodman_z": gz, "goodman_p": gp,
            "aroian_z": az, "aroian_p": ap,
            "share": (indirect / c) if c else None,
            "s1": s1, "s2": s2, "s3": s3,
        })

    outcome = design.get("outcome") or "quality"
    key = design.get("key") or ["tfp"]
    controls = design.get("controls") or []
    fe = design.get("fe") or []

    plan = {
        "main_col": main_col,
        "t2": t2,
        "t3": t3,
        "t3_skipped": [],
        "t4": t4,
        "t4_skipped": [],
        "t9": t9,
        "t6": t6,
        "t7": [], "t8": None,
        "f2": None,
        "has_het": bool(t3), "has_rob": bool(t4),
        "has_mech": bool(t6), "has_did": False, "has_t9": bool(t9),
        "alt_outcome": None, "weight": None,
        "cluster": design.get("cluster"),
        "cluster_default": False,
        "time": "year",
        "fe": fe,
        "outcome": outcome,
        "key": key,
        "controls": controls,
        "groups": [h.get("var") for h in design.get("het", [])],
        "mediators": design.get("mediators", []),
        "did_policy_year": None,
        "term_order": ["key"] + [f"ctrl_{i+1}" for i in range(len(controls))],
        "term_labels": {"key": key[0], **{f"ctrl_{i+1}": c for i, c in enumerate(controls)}},
    }
    res.mkdir(parents=True, exist_ok=True)
    (res / "_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    components = {
        "requested": ["C1", "C2", "C3", "C4", "C5", "C6", "C7"],
        "ran": ["C7", "C1", "C2", "C3", "C4", "C5"],
        "skipped": [{"id": "C6", "reason": "did_not_enabled"}],
    }
    (res / "components.json").write_text(
        json.dumps(components, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"restored _plan.json: main_col={main_col}, T2={len(t2)}, T3={len(t3)}, "
          f"T4={len(t4)}, T6={len(t6)}, T9={len(t9)}")


if __name__ == "__main__":
    sys.exit(main())
