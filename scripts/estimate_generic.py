"""按用户的研究设计估计，而不是按固定协议估计。

分析分成三层，和页面上的三组选项一一对应：

**必做**（任何一份面板数据都该先看）

* ``T1``  描述性统计（全样本；核心解释变量是 0/1 时再分组比较）
* ``T2``  基准回归：混合 OLS → 加控制变量 → 加固定效应 → 换聚类，四列递进

**按研究目的选择**

* ``T6a/T6b`` 中介机制：三步法（总效应 c、路径 a、路径 b 与直接效应 c'）+ Sobel 检验
* ``T7/T8``   双重差分：静态 DID、事件研究（平行趋势）、安慰剂检验（``F2``）

**按数据结构选择**

* ``T3``  异质性：按 0/1、中位数、均值或自定义阈值分样本
* ``T4``  稳健性：缩尾、替换因变量、替换核心变量、滞后、缩短区间、自定义子样本、2SLS、加权

``_plan.json`` 记录本次实际生成了哪些列，报告层据此决定写什么，而不是猜。每个系数仍由
SDK 写进 ``results/*.json``，正文只从这些文件读数——换一套数据、换一个因变量，估计这段
代码不用改，变的只是列。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from econlab.design import Design  # noqa: E402
from econlab.sdk import emit_check, emit_estimate, emit_table  # noqa: E402


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _normal_p(z: float) -> float:
    """双侧正态 p 值，用于 Sobel 检验（不引 scipy，避免多一个依赖）。"""
    from math import erfc, sqrt

    return float(erfc(abs(z) / sqrt(2)))


# ---------------------------------------------------------------- 中介检验的底层工具


def _codes(series: pd.Series) -> np.ndarray:
    """一列 → 0..G-1 的整数编码，供 bincount 求组内均值。"""
    return pd.factorize(series, sort=False)[0].astype(np.int64)


def _demean(v: np.ndarray, codes: list[np.ndarray]) -> np.ndarray:
    """按固定效应去均值（多维时交替投影）。

    与 pyfixest 的组内变换是同一件事：单维时一次投影即精确解，多维时反复投影到收敛。
    Bootstrap 里要用它替代 ``feols``——一次 feols 的公式解析要 3 秒左右，重抽 500 次
    等于 25 分钟；这里一次约几毫秒，而点估计与 feols 一致到小数点后十几位。
    """
    out = np.asarray(v, dtype=float).copy()
    rounds = 1 if len(codes) <= 1 else 12
    for _ in range(rounds):
        prev = out.copy()
        for g in codes:
            cnt = np.bincount(g)
            sums = np.bincount(g, weights=out)
            out -= (sums / np.maximum(cnt, 1))[g]
        if len(codes) > 1 and np.max(np.abs(out - prev)) < 1e-10:
            break
    return out


def _ols(y: np.ndarray, X: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def _sobel_like(a: float, b: float, sa: float, sb: float, plus: float) -> float | None:
    """Sobel / Aroian / Goodman 三个版本共用的一条式子。

    ``plus=0`` 是 Sobel (1982) 的一阶近似，``+1`` 是 Aroian (1944) 的修正，
    ``-1`` 是 Goodman (1960) 的修正。三者的差别只在一项 ``sa^2 * sb^2``。
    """
    var = b * b * sa * sa + a * a * sb * sb + plus * sa * sa * sb * sb
    if var <= 0:
        return None
    return float(a * b / var**0.5)


def _cluster_bootstrap(
    data: pd.DataFrame,
    *,
    y: str,
    key: str,
    med: str,
    controls: list[str],
    fe: list[str],
    cluster: str | None,
    a: float,
    b: float,
    reps: int = 500,
    seed: int = 20260101,
    time_budget_s: float = 90.0,
) -> dict:
    """按聚类层级重抽的百分位 Bootstrap，估计间接效应 ``a*b`` 的抽样分布。

    重抽单位是**聚类层级**（没有聚类时退化为观测）。按观测重抽会打散聚类内的相关结构，
    得到的置信区间比真实情况窄，恰好把聚类要处理的问题又引回来。

    先做一次全样本估计，与 pyfixest 的 a、b 对照；对不上（例如固定效应没收敛）就返回空，
    宁可这条检验不报，也不报一个与自己主结果不自洽的区间。

    **计算量保护**：每次重抽都要在重抽样本上重做双向固定效应去均值（21 列 × 交替投影），
    20 万行 × 4 万聚类下 500 次要 400+ 秒，会把整个估计子进程拖到超时被杀（表现为
    423 秒异常退出、_plan.json 没写出）。这里加两道闸：
    ① 按样本规模自适应降低目标次数（大样本 200 次足够稳）；
    ② 硬时间预算 ``time_budget_s``，到点就用已完成的 draws 收尾，
    只要 ≥50 次照样给置信区间，并在结果里记下实际次数与"是否被预算截断"。
    统计上 200 次重抽的百分位区间与 500 次差异极小，牺牲的那点精度远小于"整条检验丢失"。
    """
    cols = [y, key, med, *controls, *fe, *([cluster] if cluster else [])]
    df = data[[c for c in dict.fromkeys(cols) if c in data.columns]].dropna()
    if len(df) < 100:
        return {}

    Y = df[y].to_numpy(dtype=float)
    K = df[key].to_numpy(dtype=float)
    M = df[med].to_numpy(dtype=float)
    C = df[controls].to_numpy(dtype=float) if controls else np.empty((len(df), 0))
    fe_codes = [_codes(df[c]) for c in fe if c in df.columns]
    cl_codes = _codes(df[cluster]) if cluster and cluster in df.columns else np.arange(len(df))

    # 设计矩阵：式 (1) med ~ key + controls；式 (2) y ~ key + med + controls
    X1 = np.column_stack([np.ones(len(df)), K, C])
    X2 = np.column_stack([np.ones(len(df)), K, M, C])

    def pair(idx: np.ndarray | None = None) -> tuple[float, float]:
        """在给定样本（None 表示全样本）上估 a、b。"""
        if idx is None:
            sub_codes = fe_codes
            yv, mv, x1, x2 = Y, M, X1, X2
        else:
            sub_codes = [g[idx] for g in fe_codes]
            yv, mv, x1, x2 = Y[idx], M[idx], X1[idx], X2[idx]
        if sub_codes:
            x1 = np.column_stack([_demean(x1[:, j], sub_codes) for j in range(x1.shape[1])])
            x2 = np.column_stack([_demean(x2[:, j], sub_codes) for j in range(x2.shape[1])])
            yv, mv = _demean(yv, sub_codes), _demean(mv, sub_codes)
            # 去均值后常数项恒为 0，从设计矩阵里去掉，避免奇异
            x1, x2 = x1[:, 1:], x2[:, 1:]
            i_a, i_b = 0, 1
        else:
            # 没有固定效应时保留常数项，系数位置各后移一位
            i_a, i_b = 1, 2
        a_hat = _ols(mv, x1)  # 式 (1)：中介变量对核心解释变量
        b_hat = _ols(yv, x2)  # 式 (2)：因变量对核心解释变量与中介变量
        return float(a_hat[i_a]), float(b_hat[i_b])

    try:
        a0, b0 = pair()
    except Exception as exc:  # noqa: BLE001
        print(f"[bootstrap] 全样本估计失败：{exc}")
        return {}
    if abs(a0 - a) > max(1e-3, 1e-3 * abs(a)) or abs(b0 - b) > max(1e-3, 1e-3 * abs(b)):
        print(f"[bootstrap] 组内变换与 pyfixest 不一致（a {a0:.5f} vs {a:.5f}，b {b0:.5f} vs {b:.5f}），跳过")
        return {}

    # 每个聚类成员的行号，供整体重抽用
    order = np.argsort(cl_codes, kind="stable")
    bounds = np.searchsorted(cl_codes[order], np.arange(cl_codes.max() + 2))
    members = [order[bounds[i]: bounds[i + 1]] for i in range(cl_codes.max() + 1)]
    members = [m for m in members if len(m)]

    # 自适应次数：大样本下双 FE 去均值很贵，200 次的百分位区间已足够稳定。
    n = len(df)
    if n >= 100_000:
        reps = min(reps, 200)
    elif n >= 30_000:
        reps = min(reps, 300)

    rng = np.random.default_rng(seed)
    draws: list[float] = []
    deadline = time.monotonic() + time_budget_s
    hit_budget = False
    for i in range(reps):
        # 每 10 次查一次时钟：到预算就停，用已完成的 draws 收尾，不让子进程被拖垮。
        if i and i % 10 == 0 and time.monotonic() > deadline:
            hit_budget = True
            break
        pick = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[i] for i in pick])
        try:
            av, bv = pair(idx)
        except Exception:  # noqa: BLE001 - 个别重抽样本奇异，跳过即可
            continue
        draws.append(av * bv)

    if len(draws) < 50:
        return {}
    arr = np.array(draws)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p = 2 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0)))
    return {
        "boot_reps": int(len(arr)),
        "boot_se": float(arr.std(ddof=1)),
        "boot_ci_lo": float(lo),
        "boot_ci_hi": float(hi),
        "boot_p": float(min(1.0, p)),
        "boot_cluster": cluster or "观测",
        "boot_budget_hit": bool(hit_budget),
    }


class Ctx:
    def __init__(self, panel: Path, info: dict, design: Design) -> None:
        self.df = pd.read_csv(panel)
        self.info = info
        self.design = design
        r = info["resolved"]
        self.labels: dict[str, str] = info["labels"]
        self.binary: dict[str, bool] = info.get("binary") or {}
        self.ranges: dict[str, dict] = info.get("ranges") or {}
        self.roles: dict[str, str] = info.get("roles") or {}
        # 类别列编码前的原值顺序（面板里是 0/1/2，用户填的是「东/中/西」）
        self.category_values: dict[str, list[str]] = info.get("category_values") or {}
        self.y: str = r["outcome"]
        self.keys: list[str] = r["key"]
        self.ctrls: list[str] = r["controls"]
        self.fe: list[str] = r["fe"]
        self.cluster: str | None = r.get("cluster")
        # 聚类层级是推断出来的（用户没选）还是用户明确指定的：正文里"聚类到 X 层面"
        # 与"异方差稳健"两种口径都要说清楚，否则读者会以为这层聚类是数据自带的。
        self.cluster_default: bool = bool(r.get("cluster_default"))
        self.weight: str | None = r.get("weight")
        self.groups: list[str] = r.get("groups") or []
        self.mediators: list[str] = r.get("mediators") or []
        self.alt: str | None = r.get("alt_outcome")
        self.time: str | None = r.get("time")
        # 单位列不能和年份列是同一列：用户把"聚类到年份"当作标准误层级是完全合理的，
        # 但那样就没有个体维度了，组内滞后/安慰剂重抽都做不了，只能显式退回 None。
        guess_unit = r.get("unit") or r.get("cluster")
        self.unit: str | None = guess_unit if guess_unit and guess_unit != self.time else None
        self.data_hash = _hash(panel.read_text(encoding="utf-8", errors="ignore")[: 2 * 10**6])

    def label(self, col: str | None) -> str:
        return self.labels.get(col, col) if col else ""

    def fe_label(self, col: str | None) -> str:
        """固定效应的中文名：个体 / 年份直接用角色，其余退回列名。

        与 ``manuscript_generic._fe_rows`` 保持同一套措辞，免得表里写"个体固定效应"、
        表注里写"f_p_c_id"，读者要自己猜是不是同一个东西。
        """
        if not col:
            return ""
        if col == self.unit:
            return "个体固定效应"
        if col == self.time:
            return "年份固定效应"
        return f"{self.label(col)} 固定效应"

    def resolve(self, raw: str | None) -> str | None:
        """原始列名 → 整理后的列名。

        设计文件里存的是用户在页面上点的**原始**列名（``企业规模``），而面板里是
        ``x3``。异质性、稳健性、DID 都从设计文件里取列，因此必须先翻一次。
        """
        if not raw:
            return None
        if raw in self.df.columns:
            return raw
        for name, original in self.labels.items():
            if str(original) == str(raw):
                return name
        return None

    def is_binary(self, col: str) -> bool:
        if col in self.binary:
            return bool(self.binary[col])
        return self.ranges.get(col, {}).get("n", 99) <= 2

    def col_for(self, role: str) -> list[str]:
        """反查某个原始列被整理成了哪个标识符（稳健性里"换一列"要用）。"""
        return [c for c, r in self.roles.items() if r == role]

    def term_order(self) -> list[str]:
        ids = ["key"] + [f"key{i}" for i in range(2, len(self.keys) + 1)]
        return ids + [f"ctrl_{i}" for i in range(1, len(self.ctrls) + 1)]


# --------------------------------------------------------------------- 估计


def _specs(
    ctx: Ctx,
    keys: list[str],
    ctrls: list[str],
    extra: list[dict] | None = None,
    *,
    key_label: str | None = None,
    match_key: str | None = None,
) -> list[dict]:
    """声明要回传的系数。

    ``keys`` 是公式里用的列名，``match_key`` 是结果里那个系数**真实的名字**——
    2SLS 下 pyfixest 会把内生变量改叫 ``fit_x``，两者不一致时以 match_key 为准。
    """
    specs: list[dict] = []
    if keys:
        specs.append(
            {
                "term_id": "key",
                "label_zh": key_label or ctx.label(keys[0]),
                "match": {"exact": match_key or keys[0]},
            }
        )
        for i, k in enumerate(keys[1:], start=2):
            specs.append({"term_id": f"key{i}", "label_zh": ctx.label(k), "match": {"exact": k}})
    for i, c in enumerate(ctrls, start=1):
        specs.append({"term_id": f"ctrl_{i}", "label_zh": ctx.label(c), "match": {"exact": c}})
    for s in extra or []:
        specs.append(s)
    return specs


def _iv_diagnostics(
    df: pd.DataFrame,
    dv: str,
    endog: str,
    ctrls: list[str],
    fe: list[str],
    ivs: list[str],
    resid: np.ndarray | None = None,
) -> dict:
    """2SLS 的识别与弱工具检验：Anderson LM、Cragg–Donald F、Sargan。

    pyfixest 只给第一阶段 F，而审稿人要看的至少是三件事：方程能不能被识别、
    工具是不是弱、过度识别约束成不成立。前两个必须自己算。

    算法是 FWL 两步：先把内生变量与每个工具变量分别对控制变量与固定效应回归、
    取残差，再在残差上做一次回归。这一步的 $R^2$ 就是"剔除外生部分之后工具对内生
    变量的解释力"，于是

        Anderson LM = n R^2 ~ chi2(k)
        Cragg-Donald F = (R^2/k) / ((1-R^2)/(n-k-1)) ~ F(k, n-k-1)

    $k$ 为工具变量个数。恰好识别（k=1）时过度识别检验无从谈起，如实留空，
    而不是拿一个恒等于零的 J 值充数。
    """
    need = [c for c in dict.fromkeys([dv, endog, *ctrls, *fe, *ivs]) if c in df.columns]
    if len(need) < 2 or not ivs:
        return {}
    d = df[need].dropna()
    n, k = len(d), len(ivs)
    if n < max(50, k + 10):
        return {}

    rhs = " + ".join(ctrls) or "1"
    tail = f" | {' + '.join(fe)}" if fe else ""
    try:
        u = np.asarray(pf.feols(f"{endog} ~ {rhs}{tail}", data=d).resid(), dtype=float)
        vcols = [
            np.asarray(pf.feols(f"{z} ~ {rhs}{tail}", data=d).resid(), dtype=float) for z in ivs
        ]
    except Exception as exc:  # noqa: BLE001 - 诊断失败不该让整列作废
        print(f"[iv] 诊断无法计算：{str(exc)[:120]}")
        return {}
    if len(u) != n or any(len(v) != n for v in vcols):
        return {}

    V = np.column_stack(vcols)
    X = np.column_stack([np.ones(n), V])
    try:
        coef, *_ = np.linalg.lstsq(X, u, rcond=None)
    except Exception:  # noqa: BLE001
        return {}
    e = u - X @ coef
    sst = float(((u - u.mean()) ** 2).sum())
    if sst <= 0:
        return {}
    r2 = min(1.0, max(0.0, 1.0 - float(e @ e) / sst))

    lm = n * r2
    df2 = max(1, n - k - 1)
    # 单个工具时这个式子就是 Cragg–Donald 统计量本身（等于第一阶段 F）；
    # 多工具时真正的 CD 是最小特征值，这里不给近似值，宁可留空。
    cd = ((r2 / k) / ((1 - r2) / df2)) if (k == 1 and r2 < 1) else None
    out: dict = {
        "n": n,
        "n_instr": k,
        "partial_r2": r2,
        "anderson_lm": lm,
        "anderson_df": k,
        "anderson_p": None,
        "cd_f": cd,
        "cd_df1": k,
        "cd_df2": df2,
        "cd_p": None,
    }
    try:  # scipy 只在有它的时候才用来算 p 值，没有就留 None
        from scipy import stats

        out["anderson_p"] = float(stats.chi2.sf(lm, k))
        if cd is not None:
            out["cd_p"] = float(stats.f.sf(cd, k, df2))
    except Exception:  # noqa: BLE001
        pass

    # 过度识别：只有工具数多于内生变量时才可检验。这里报的是同方差下的
    # Sargan 统计量（= n R^2），与 Hansen J 在稳健推断下并不等价，表注里会写清楚。
    if k > 1 and resid is not None and len(resid) == n:
        e2 = np.asarray(resid, dtype=float)
        sst2 = float(((e2 - e2.mean()) ** 2).sum())
        if sst2 > 0:
            bj, *_ = np.linalg.lstsq(X, e2, rcond=None)
            ej = e2 - X @ bj
            j = n * max(0.0, 1.0 - float(ej @ ej) / sst2)
            out.update({"sargan": j, "sargan_df": k - 1, "sargan_p": None})
            try:
                from scipy import stats

                out["sargan_p"] = float(stats.chi2.sf(j, k - 1))
            except Exception:  # noqa: BLE001
                pass
    return out


def fit(
    ctx: Ctx,
    table_id: str,
    col: str,
    *,
    fe: list[str],
    weights: str | None = None,
    cluster: str | None = None,
    use_design_cluster: bool = True,
    data: pd.DataFrame | None = None,
    outcome: str | None = None,
    controls: bool = True,
    keys: list[str] | None = None,
    extra_cols: list[str] | None = None,
    extra_terms: list[dict] | None = None,
    key_label: str | None = None,
    match_key: str | None = None,
    iv: str | None = None,
    extra: dict | None = None,
    require_key: bool = True,
) -> dict | None:
    """估一列。返回 SDK 的 payload；估不出来返回 ``None`` 并把原因打进日志。

    与旧版的差别：核心变量可以临时换（替换核心变量、滞后、DID 的交互项），
    也可以追加系数（中介变量、事件研究各期），因此 ``keys`` 与 ``extra_terms``
    都交给调用方，函数本身不再假定"核心变量永远是 ctx.keys"。
    """
    df = ctx.df if data is None else data
    dv = outcome or ctx.y
    ks = list(ctx.keys if keys is None else keys)
    cs = list(ctx.ctrls) if controls else []
    if iv:
        # 2SLS 里内生变量不能再出现在右侧协变量里：pyfixest 会直接拒绝，
        # 语法是 ``y ~ 控制变量 | 固定效应 | 内生变量 ~ 工具变量``。
        rhs = " + ".join([*cs, *(extra_cols or [])]) or "1"
        fml = f"{dv} ~ {rhs}"
        if fe:
            fml += f" | {' + '.join(fe)}"
        fml += f" | {ks[0]} ~ {iv}"
    else:
        rhs = " + ".join([*ks, *cs, *(extra_cols or [])])
        if not rhs:
            print(f"[skip] {table_id}: 右侧没有任何变量")
            return None
        fml = f"{dv} ~ {rhs}" + (f" | {' + '.join(fe)}" if fe else "")
    # pyfixest 在给了固定效应时默认就按第一个固定效应聚类；基准表要展示"加聚类"
    # 这一步的效果，所以第 (3) 列必须显式关掉聚类（use_design_cluster=False），
    # 否则两列标准误一模一样。
    cl = (cluster or ctx.cluster) if use_design_cluster else cluster
    kwargs: dict = {"data": df, "vcov": {"CRV1": cl} if cl else "HC1"}
    if weights:
        kwargs["weights"] = weights

    t0 = time.monotonic()
    try:
        model = pf.feols(fml, **kwargs)
    except Exception as exc:  # 共线、奇异、样本不足都走这里
        print(f"[skip] {table_id}: {fml} -> {str(exc)[:160]}")
        return None

    present = set()
    try:
        present = set(model.coef().index)
    except Exception:
        pass
    # 2SLS 下内生变量的系数名随 pyfixest 版本变化（有的叫 k1，有的叫 fit_k1），
    # 与其猜，不如在结果里认一个最像的。
    if iv and match_key is None:
        for cand in (ks[0], f"fit_{ks[0]}"):
            if cand in present:
                match_key = cand
                break
        else:
            match_key = next((n for n in present if n.endswith(ks[0])), ks[0])
    specs = _specs(ctx, ks, cs, extra_terms, key_label=key_label, match_key=match_key)
    # 只声明真的出现在结果里的系数：事件研究里某一期可能整列为零被丢掉，
    # 声明一个不存在的 term 会让 emit_estimate 直接抛错、整列作废。
    if present:
        specs = [s for s in specs if s["match"].get("exact") in present]

    payload_extra = {
        "formula": fml,
        "vcov": cl,
        "fe": fe,
        "weights": weights,
        "dropped_vars": list(getattr(model, "_collin_vars", []) or []),
        "data_hash": ctx.data_hash,
        "outcome": ctx.label(dv),
        "outcome_col": dv,
        "r2": float(model._r2) if getattr(model, "_r2", None) is not None else None,
    }
    if iv:
        payload_extra["instrument"] = ctx.label(iv)
        payload_extra["endogenous"] = ctx.label(ks[0])
        try:  # 第一阶段 F 值：弱工具判断要它，取不到不影响主结果
            first = getattr(model, "_model_1st_stage", None)
            stat = getattr(first, "_f_statistic", None) if first is not None else None
            if stat is not None:
                payload_extra["first_stage_F"] = float(np.asarray(stat).ravel()[0])
        except Exception:
            pass
        # 识别与弱工具的完整检验：第一阶段 F 只是其中一项，正文要报的是
        # Anderson LM（不可识别）与 Cragg-Donald F（弱工具）。
        ivs = [s.strip() for s in str(iv).replace("，", ",").split(",") if s.strip()]
        try:
            res = np.asarray(model.resid(), dtype=float)
        except Exception:  # noqa: BLE001
            res = None
        try:
            diag = _iv_diagnostics(df, dv, ks[0], cs, fe, ivs, resid=res)
        except Exception as exc:  # noqa: BLE001
            print(f"[iv] 诊断异常：{str(exc)[:160]}")
            diag = {}
        if diag:
            payload_extra["iv_diag"] = diag
    payload_extra.update(extra or {})
    try:
        payload = emit_estimate(table_id, model, specs, spec_id=col, extra=payload_extra)
    except RuntimeError as exc:
        print(f"[skip] {table_id}: 系数解析失败 {str(exc)[:160]}")
        return None
    if require_key:
        key_row = (payload.get("terms") or {}).get("key") or {}
        if key_row.get("coef") is None:
            print(f"[skip] {table_id}: 核心解释变量被固定效应吸收（{fml}）")
            Path(payload["_result_path"]).unlink(missing_ok=True)
            return None
    print(f"    {table_id}: {time.monotonic() - t0:.1f}s  {fml}")
    return payload



# --------------------------------------------------------------------- 必做：描述统计


def describe(ctx: Ctx) -> None:
    df = ctx.df
    split = ctx.keys[0] if ctx.keys and ctx.is_binary(ctx.keys[0]) else None
    rows, seen = [], set()
    for col in [ctx.y, *ctx.keys, *ctx.ctrls, *ctx.groups, *ctx.mediators]:
        if col in seen or col not in df.columns:
            continue
        seen.add(col)
        s = df[col].dropna()
        if s.empty:
            continue
        row = {
            "code": col,
            "var": ctx.label(col),
            "n": int(len(s)),
            "mean": float(s.mean()),
            "sd": float(s.std()),
            "min": float(s.min()),
            "p25": float(s.quantile(0.25)),
            "p50": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "max": float(s.max()),
        }
        if split and col != split:
            a, b = df.loc[df[split] == 1, col].dropna(), df.loc[df[split] == 0, col].dropna()
            if len(a) > 2 and len(b) > 2:
                se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
                row.update(
                    {
                        "mean_g1": float(a.mean()),
                        "mean_g0": float(b.mean()),
                        "diff": float(a.mean() - b.mean()),
                        "t": float((a.mean() - b.mean()) / se) if se > 0 else None,
                    }
                )
        rows.append(row)
    # 相关系数：正文要用它做一段"相关分析"（方向是否与回归一致、有没有共线嫌疑）。
    # 只算 y / 核心变量 / 控制变量 / 中介变量 四组，不把固定效应的 id 列混进来——
    # 把个体编号当变量求相关系数没有意义。
    corr_extra: dict = {}
    corr_cols = [c for c in dict.fromkeys([ctx.y, *ctx.keys, *ctx.ctrls, *ctx.mediators]) if c in df.columns]
    if len(corr_cols) >= 2:
        cm = df[corr_cols].corr(numeric_only=True)
        pairs = []
        for i, ca in enumerate(corr_cols):
            for cb in corr_cols[i + 1:]:
                v = cm.loc[ca, cb]
                if pd.notna(v):
                    pairs.append({"a": ctx.label(ca), "b": ctx.label(cb), "r": float(v),
                                  "a_col": ca, "b_col": cb})
        reg_cols = set(ctx.keys) | set(ctx.ctrls)
        reg_pairs = [p for p in pairs if p["a_col"] in reg_cols and p["b_col"] in reg_cols]
        worst = max(reg_pairs, key=lambda p: abs(p["r"])) if reg_pairs else None
        corr_extra = {
            "y_key": next(
                (p["r"] for p in pairs if {p["a_col"], p["b_col"]} == {ctx.y, ctx.keys[0]}), None
            ),
            "max_pair": worst,
            "n_pairs": len(pairs),
        }

    emit_table(
        "T1",
        rows,
        columns=["var", "n", "mean", "p25", "p75", "sd", "max", "min"],
        caption="描述性统计",
        extra={"split": split, "split_label": ctx.label(split) if split else None, "corr": corr_extra},
    )


# --------------------------------------------------------------------- 必做：基准 OLS


def main_table(ctx: Ctx) -> list[dict]:
    """混合 OLS 单独成列，再逐层加控制、固定效应与聚类。

    四列是**单调递进**的：每加一列只改一件事（先控制变量、再固定效应、再聚类），
    读者才能看出系数与标准误各自是被哪一步改的。第 (1) 列故意不放任何固定效应，
    它回答的是"如果不做任何处理，双变量相关有多大"，后面几列的收缩幅度才有参照系。
    """
    # use_design_cluster=False 表示这一列**不做聚类**（HC1）：pyfixest 只要给了固定效应
    # 就会默认按第一个固定效应聚类，不显式关掉的话，第 (3)、(4) 两列的标准误会一模一样，
    # "加聚类"这一步在表里就看不出来了。
    plan = [
        {"col": "c1", "label": "(1) 混合 OLS", "fe": [], "controls": False,
         "cluster": None, "weights": None, "use_design_cluster": False},
        {"col": "c2", "label": "(2) 加控制变量", "fe": [], "controls": True,
         "cluster": None, "weights": None, "use_design_cluster": False},
    ]
    if ctx.fe:
        plan.append(
            {"col": "c3", "label": "(3) 加固定效应", "fe": ctx.fe, "controls": True,
             "cluster": None, "weights": None, "use_design_cluster": False}
        )
        # 第 (4) 列必须是**用户在设计里选的聚类层级**，不能自作主张换成年份：
        # 异质性、稳健性、机制、DID 各表都按 ctx.cluster 算标准误，基准列如果换一个口径，
        # 正文里"基准系数 0.25"与后面各表的对照就不是同一件事了。
        if ctx.cluster:
            plan.append(
                {
                    "col": "c4",
                    "label": f"(4) 聚类到{ctx.label(ctx.cluster)}",
                    "fe": ctx.fe,
                    "controls": True,
                    "cluster": ctx.cluster,
                    "weights": None,
                    "use_design_cluster": True,
                }
            )
        if ctx.weight:
            plan.append(
                {
                    "col": "c5",
                    "label": "(5) 加权估计",
                    "fe": ctx.fe,
                    "controls": True,
                    "cluster": ctx.cluster,
                    "weights": ctx.weight,
                    "use_design_cluster": True,
                }
            )

    made = []
    for p in plan:
        payload = fit(
            ctx,
            f"T2_{p['col']}",
            p["col"],
            fe=p["fe"],
            weights=p["weights"],
            cluster=p["cluster"],
            use_design_cluster=p.get("use_design_cluster", True),
            controls=p["controls"],
        )
        if payload:
            made.append(p)
    return made


# --------------------------------------------------------------------- 必做：推断口径比较


def vcov_compare(ctx: Ctx) -> list[dict]:
    """同一模型在不同固定效应 / 标准误设定下的并列估计。

    这张表存在的理由：**聚类层级不是必填项，而是模型设定的一部分**。混合 OLS 没有面板
    结构可聚，异方差稳健就够；面板回归聚到个体、聚到年份、还是双向聚类，给出的标准误
    可能差好几倍，显著性甚至方向判断都会变。与其让用户盲选一个、后面所有表都跟着它走，
    不如把常见做法一次算完并列出来，让"结论对推断口径有多敏感"自己说话。
    """
    unit = ctx.unit or ctx.cluster
    time = ctx.time

    def role(col: str | None) -> str:
        """列名换成人话：个体维度叫"个体"，年份维度叫"年份"，其余退回变量标签。

        表头写"(4) 聚类到企业编号"会把七列挤成一团——七个表头各带一个四字变量名，
        tiny 字号也放不下。技术性的列名留给 do 文件与表注，表头只用角色词。
        """
        if col and col == unit:
            return "个体"
        if col and col == time:
            return "年份"
        return ctx.label(col)

    unit_name, time_name = role(unit), role(time)
    specs: list[dict] = [
        # (1) 是"裸"混合 OLS：只有核心解释变量。它和 (2) 的差就是控制变量的贡献，
        # 和 (3) 的差就是个体固定效应的贡献——每一列都只比上一列多一样东西。
        {"col": "v1", "label": "(1) 混合 OLS", "fe": [], "cluster": None, "vcov": "HC1",
         "controls": False},
        {"col": "v2", "label": "(2) 加控制变量", "fe": [], "cluster": None, "vcov": "HC1"},
    ]
    if unit:
        specs += [
            {"col": "v3", "label": "(3) 个体固定效应", "fe": [unit], "cluster": None, "vcov": "HC1"},
            {"col": "v4", "label": f"(4) 聚类：{unit_name}", "fe": [unit],
             "cluster": unit, "vcov": unit_name},
        ]
    if unit and time:
        specs += [
            {"col": "v5", "label": f"(5) 聚类：{time_name}", "fe": [unit],
             "cluster": time, "vcov": time_name},
            {"col": "v6", "label": "(6) 双向固定效应", "fe": [unit, time],
             "cluster": unit, "vcov": unit_name},
            {"col": "v7", "label": "(7) 双向聚类", "fe": [unit, time],
             "cluster": f"{unit} + {time}", "vcov": f"{unit_name}+{time_name}"},
        ]
    # 列太少（既没有个体也没有年份维度）说明这份数据没有可比的推断口径，
    # 与其出一张只有两列的"比较表"，不如不出、正文也不提。
    if len(specs) < 3:
        return []

    made: list[dict] = []
    # 先把样本按"所有列都会用到的变量"求交集固定下来：第 (1) 列不含控制变量，
    # 若让它用各自的最大样本，七列的 N 就不一样，"只换设定"的比较也就不成立了。
    need = [ctx.y, *ctx.keys, *ctx.ctrls]
    need += [c for c in (unit, time) if c and c not in need]
    data = ctx.df.dropna(subset=[c for c in need if c in ctx.df.columns])
    for spec in specs:
        payload = fit(
            ctx,
            f"T9_{spec['col']}",
            spec["col"],
            fe=spec["fe"],
            cluster=spec["cluster"],
            use_design_cluster=False,
            controls=spec.get("controls", True),
            data=data,
        )
        if payload:
            made.append(spec)
    return made


# --------------------------------------------------------------------- 选择性：中介机制


def mechanism(ctx: Ctx, boot_reps: int = 500) -> list[dict]:
    """三步法 + Sobel。

    三步法本身不难，难在**三步必须用同一个样本**：中介变量有缺失时，若每步各用
    各自的可用样本，a×b 与 c′ 的差值就不等于 c 了，中介占比会算出一个不可能的数。
    这里先按 y/核心变量/控制变量/固定效应/中介变量 求交集，再在同一个子样本上估三式。
    """
    made: list[dict] = []
    if not ctx.mediators:
        return made
    # 表宽限制：一个中介变量三列，两个就六列，再多版心放不下
    for idx, med in enumerate(ctx.mediators[:2], start=1):
        tid = f"T6{'ab'[idx - 1]}" if len(ctx.mediators) <= 2 else f"T6_{idx}"
        base_cols = [c for c in [ctx.y, *ctx.keys, *ctx.ctrls, med, ctx.cluster, *ctx.fe] if c]
        sub = ctx.df.dropna(subset=[c for c in base_cols if c in ctx.df.columns]).copy()
        if len(sub) < 100:
            print(f"[skip] {tid}: 中介变量 {ctx.label(med)} 的可用样本只有 {len(sub)} 行")
            continue

        s1 = fit(ctx, f"{tid}_s1", "s1", fe=ctx.fe, data=sub,
                 extra={"role": "total", "mediator": ctx.label(med)})
        s2 = fit(ctx, f"{tid}_s2", "s2", fe=ctx.fe, data=sub, outcome=med,
                 extra={"role": "path_a", "mediator": ctx.label(med)})
        s3 = fit(
            ctx, f"{tid}_s3", "s3", fe=ctx.fe, data=sub, extra_cols=[med],
            extra_terms=[{"term_id": "med", "label_zh": ctx.label(med), "match": {"exact": med}}],
            extra={"role": "direct", "mediator": ctx.label(med)},
        )
        if not (s1 and s2 and s3):
            print(f"[skip] {tid}: {ctx.label(med)} 的三步法有一列估不出来")
            continue

        a = ((s2.get("terms") or {}).get("key") or {}).get("coef")
        sa = ((s2.get("terms") or {}).get("key") or {}).get("se")
        b = ((s3.get("terms") or {}).get("med") or {}).get("coef")
        sb = ((s3.get("terms") or {}).get("med") or {}).get("se")
        c = ((s1.get("terms") or {}).get("key") or {}).get("coef")
        cp = ((s3.get("terms") or {}).get("key") or {}).get("coef")
        if None in (a, b, sa, sb):
            print(f"[skip] {tid}: {ctx.label(med)} 的 a 或 b 系数缺失")
            continue
        denom = (b**2) * (sa**2) + (a**2) * (sb**2)
        z = (a * b) / (denom**0.5) if denom > 0 else None
        p = _normal_p(z) if z is not None else None
        # 两个修正版本：Aroian 在方差里加 sa²sb²，Goodman 减 sa²sb²。
        # 三者的点估计相同，只差标准误里的那一项；样本量中等时它们常常给出不同的结论，
        # 一起报出来才能看出"显著性"有没有坐在刀刃上。
        z_ar = _sobel_like(a, b, sa, sb, +1.0)
        z_gd = _sobel_like(a, b, sa, sb, -1.0)
        indirect = a * b
        share = indirect / c if c not in (None, 0) else None
        # Bootstrap 按聚类层级重抽；这一步能把 a×b 的偏态分布如实反映出来，
        # 也是 Sobel 一类对称近似最容易出错的地方。
        boot = {}
        try:
            boot = _cluster_bootstrap(
                sub, y=ctx.y, key=ctx.keys[0], med=med, controls=ctx.ctrls,
                fe=ctx.fe, cluster=ctx.cluster, a=a, b=b, reps=boot_reps,
            )
        except Exception as exc:  # noqa: BLE001 - 这条检验失败不该让整节消失
            print(f"[bootstrap] {ctx.label(med)} 失败：{type(exc).__name__}: {exc}")
        made.append(
            {
                "col": f"{tid}_s3",  # 表格主列的 id
                "table": tid,
                "mediator": ctx.label(med),
                "mediator_col": med,
                "a": a, "se_a": sa, "b": b, "se_b": sb,
                "c": c, "c_prime": cp,
                "indirect": indirect, "sobel_z": z, "sobel_p": p,
                "goodman_z": z_gd, "goodman_p": _normal_p(z_gd) if z_gd is not None else None,
                "aroian_z": z_ar, "aroian_p": _normal_p(z_ar) if z_ar is not None else None,
                **boot,
                "share": share, "n": int(len(sub)),
                "s1": f"{tid}_s1", "s2": f"{tid}_s2", "s3": f"{tid}_s3",
            }
        )

    if made:
        # 检验结果单独成表（T6s）：三步法的三列回归是 T6a/T6b，而 Sobel / Goodman /
        # Aroian / Bootstrap 这四个统计量在回归表里没有位置。
        emit_table(
            "T6s",
            made,
            columns=[
                "mediator", "c", "a", "b", "c_prime", "indirect", "share",
                "sobel_z", "sobel_p", "goodman_z", "goodman_p", "aroian_z", "aroian_p",
                "boot_se", "boot_ci_lo", "boot_ci_hi", "boot_p", "boot_reps", "n",
            ],
            caption="中介效应检验：Sobel、Goodman、Aroian 与 Bootstrap",
            extra={"boot_cluster": (made[0].get("boot_cluster") if made else None)},
        )
    return made


# --------------------------------------------------------------------- 选择性：异质性


# design 层给标签留的占位默认值。照单全收会让表头变成"高/低"，
# 比自动生成的"企业年龄 > 20"更难读，所以这些值一律当成"用户没填"。
_PLACEHOLDER_LABELS = (["高", "低"], ["低", "高"], ["1", "0"], ["0", "1"])


def _custom_labels(raw) -> list[str]:
    vals = [str(x).strip() for x in (raw or []) if str(x).strip()]
    if vals in _PLACEHOLDER_LABELS:
        return []
    return vals[:2]


def _tag(name: str, labels: list[str], i: int, fallback: str) -> str:
    """有自定义标签就只用标签本身（"国有"），否则用自动生成的"变量 = 取值"。

    不再拼成"国有企业：国有"：六列并排时这点前缀会把表头挤到贴边，
    而正文那句"国有企业分组的结果是：国有 的系数…"本身已经交代了变量。
    """
    if i < len(labels):
        return labels[i]
    return fallback


def _col_suffix(index: int) -> str:
    """第 index 组的列后缀：1->a, 2->b, … 27->aa。写作层/do 文件靠它识别组序。"""
    if index < 1:
        return "a"
    chars = ""
    n = index - 1
    while True:
        chars = chr(ord("a") + n % 26) + chars
        n = n // 26 - 1
        if n < 0:
            break
    return chars


def _split_levels(ctx: Ctx, spec: dict) -> tuple[str, list[tuple[str, pd.Series]], str, dict]:
    """把一个分组变量拆成 (说明文字, [(标签, 掩码)], 切分依据, 复现信息)。

    三种切法都要能处理"列里只有 0/1"与"列是连续的"，因此先看数据的实际取值，
    再决定按哪种方式拆；用户显式指定 mode 时以用户为准。

    第四个返回值是**这次实际用到的切点**（``{"cut": 2.197}`` 或 ``{"values": [1, 0]}``）。
    它要一路写进 ``_plan.json``：Stata 的 do 文件靠它把分组条件原样写出来，
    否则中位数/均值分组只能在 Stata 里现算，而"用户填了 0.35"这种阈值会被算成均值。
    """
    var = spec["var"]
    s = ctx.df[var]
    mode = spec.get("mode") or "auto"
    name = ctx.label(var)
    labels = _custom_labels(spec.get("labels"))

    if mode == "auto":
        mode = "binary" if ctx.is_binary(var) else "median"

    if mode == "values":
        # 多分类逐组：如「东/中/西」各成一列。values 可能是面板里的编码（0/1/2），
        # value_labels 则是用户可读的原值（东/中/西）；后者优先做表头标签。
        raw_wanted = [v for v in (spec.get("values") or []) if v is not None and str(v).strip()]
        if not raw_wanted:
            raw_wanted = list(pd.unique(s.dropna()))
        present = set(pd.unique(s.dropna()))
        wanted = [v for v in raw_wanted if v in present]
        if len(wanted) < 2:
            return name, [], mode, {}
        value_labels = [str(v) for v in (spec.get("value_labels") or [])]
        if len(value_labels) != len(wanted):
            value_labels = [str(v) for v in wanted]
        # 表头标签：自定义 labels 优先，其次是原值标签，最后是「变量 = 值」
        head_labels = labels if len(labels) == len(wanted) else value_labels
        levels = [( _tag(name, head_labels, i, f"{name} = {v}"), s == v) for i, v in enumerate(wanted)]
        return name, levels, mode, {"values": wanted, "value_labels": value_labels}

    if mode == "binary":
        vals = sorted(s.dropna().unique())[:2]
        if len(vals) < 2:
            return name, [], mode, {}
        hi, lo = vals[-1], vals[0]
        hi_txt = _tag(name, labels, 0, f"{name} = {int(hi) if float(hi).is_integer() else hi}")
        lo_txt = _tag(name, labels, 1, f"{name} = {int(lo) if float(lo).is_integer() else lo}")
        return (
            name,
            [(hi_txt, s == hi), (lo_txt, s == lo)],
            mode,
            {"values": [float(hi), float(lo)]},
        )

    cut = spec.get("cut")
    if mode == "median":
        cut = float(s.median())
        basis = "按中位数"
    elif mode == "mean":
        cut = float(s.mean())
        basis = "按均值"
    else:
        try:
            cut = float(cut)
            basis = "按阈值"
        except (TypeError, ValueError):
            # 选了"按指定阈值分高低"却把阈值留空：退回中位数，并在分组说明里讲明。
            # 早先这里直接 float(None) 抛 TypeError，会把整个估计步骤带崩——一个空输入框
            # 不该让整篇论文生成失败。
            cut = float(s.median())
            basis = "阈值未填、改按中位数"
    high = s > cut
    # 说明文字要能直接塞进表注的一层括号里，所以 basis 自带"按…"，不再套第二层括号
    txt = f"{name}（{basis} {cut:.4g} 分组）"
    hi_txt = _tag(name, labels, 0, f"{name} $>$ {cut:.4g}")
    lo_txt = _tag(name, labels, 1, f"{name} $\\leq$ {cut:.4g}")
    return txt, [(hi_txt, high), (lo_txt, ~high & s.notna())], mode, {"cut": float(cut)}


def heterogeneity(ctx: Ctx) -> tuple[list[dict], list[dict]]:
    """分样本估计。返回 (跑出来的列, 没跑出来的列)。

    没跑出来通常是核心解释变量在该子样本内被固定效应吸收（组内没有变异）。这不该
    被静默丢掉：写作层要能说清"为什么表里少了一列"，否则读者会以为漏报。
    """
    made: list[dict] = []
    skipped: list[dict] = []
    for gi, spec in enumerate(ctx.design.het_specs(), start=1):
        var = ctx.resolve(spec["var"])
        if var is None or var not in ctx.df.columns:
            print(f"[skip] 异质性: 列 {spec['var']} 不在分析面板里")
            continue
        spec = {**spec, "var": var}
        # 多分类：用户按原始列名写的是「东/中/西」，prepare 会把这类文本列
        # 编码成 0/1/2。用 panel_info 里落盘的原值顺序翻译回编码，再交给切分。
        if spec.get("mode") == "values" and str(spec.get("var")) in ctx.category_values:
            originals = ctx.category_values[var]
            wanted = [str(v) for v in (spec.get("values") or [])]
            if wanted and all(v in originals for v in wanted):
                spec = {
                    **spec,
                    "values": [float(originals.index(v)) for v in wanted],
                    "value_labels": wanted,
                }
        txt, levels, mode, extra = _split_levels(ctx, spec)
        if not levels:
            skipped.append({"col": f"g{gi}", "label": txt, "group": ctx.label(var),
                            "value": None, "n": 0, "reason": "no_variation"})
            continue
        for vi, (label, mask) in enumerate(levels, start=1):
            sub = ctx.df[mask]
            # 两组沿用 a/b 兼容旧计划；多分类用 a/b/c…，写作层与 do 文件按列尾字母定位。
            suffix = _col_suffix(vi)
            if len(sub) < 60:
                skipped.append({"col": f"g{gi}{suffix}", "label": label, "group": ctx.label(var),
                                "value": None, "n": int(len(sub)), "reason": "too_small"})
                continue
            cid = f"g{gi}{suffix}"
            payload = fit(ctx, f"T3_{cid}", cid, fe=ctx.fe, data=sub)
            # 一列一组：高/低两组的切点、取值都要跟着这一列走，不能只放在组级别，
            # 否则 do 文件里两组会写成同一个条件（低分组凭空变成高分组）。
            item = {
                "col": cid,
                "label": label,
                "group": ctx.label(var),
                "group_var": var,
                "mode": mode,
                "basis": txt,
                "value": (extra.get("values") or [None] * len(levels))[vi - 1] if vi <= len(extra.get("values") or []) else None,
                "value_label": (extra.get("value_labels") or [None] * len(levels))[vi - 1]
                if vi <= len(extra.get("value_labels") or []) else None,
                "cut": extra.get("cut"),
                "n": int(len(sub)),
            }
            if payload:
                made.append(item)
            else:
                skipped.append({**item, "reason": "absorbed"})
    return made, skipped


# --------------------------------------------------------------------- 选择性：稳健性


def _lag_by_unit_year(ctx: Ctx, df: pd.DataFrame, col: str, order: int) -> pd.Series | None:
    """组内滞后 k 期。单位列与年份列必须是两列、且都在数据里，否则没法排序。"""
    if not (ctx.unit and ctx.time) or ctx.unit == ctx.time:
        return None
    order_cols = list(dict.fromkeys([ctx.unit, ctx.time]))
    if len(order_cols) < 2 or any(c not in df.columns for c in order_cols + [col]):
        return None
    base = df[order_cols + [col]].sort_values(order_cols, kind="mergesort")
    lagged = base.groupby(ctx.unit, sort=False)[col].shift(order)
    if lagged.notna().sum() < len(df) * 0.3:
        return None
    return lagged.reindex(df.index)


def _signature(payload: dict) -> tuple:
    """把一次估计压缩成可比较的指纹，用来判断两列是不是真的不同。"""
    terms = payload.get("terms") or {}
    # 只比核心系数会误伤"加了一行平方项/多一个控制变量"的列：核心系数可能一点没变，
    # 但模型确实不同。所以把全部系数一起压进指纹。
    shape = tuple(
        (name, round(float(row.get("coef") or 0.0), 8))
        for name, row in sorted(terms.items())
        if row.get("coef") is not None
    )
    return (shape, int(payload.get("n") or 0))


def _fit_quantile(ctx: "Ctx", table_id: str, col: str, q: float) -> dict | None:
    """分位数回归的一列。

    与 ``fit`` 的差别只有估计器：低基数固定效应放虚拟变量、标准误按设计里的层级聚类，
    结果仍然走 ``emit_estimate`` 落盘，所以表格、claim、sha 校验全部一致。
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        print("[skip] 未安装 statsmodels，分位数回归跳过")
        return None

    keys = list(ctx.keys)
    ctrls = list(ctx.ctrls)
    cols = [ctx.y, *keys, *ctrls]
    fe = list(ctx.fe)
    need = cols + fe + ([ctx.cluster] if ctx.cluster else [])
    data = ctx.df[need].dropna(subset=cols)
    if len(data) < 200:
        return None

    # 分位数回归没有现成的 FE 吸收实现。对类别少的固定效应（年份、行业）直接放虚拟变量，
    # 对个体这种上万个类别的不放——虚拟变量矩阵会爆掉，而对残差化数据做分位数回归
    # 实测会退化成一个几乎不随 q 变化的系数，报出来反而误导。
    fe_used, fe_skipped = [], []
    for f in fe:
        if data[f].nunique() <= 60:
            fe_used.append(f)
        else:
            fe_skipped.append(f)
    parts = [*keys, *ctrls]
    dummies = []
    for f in fe_used:
        dm = pd.get_dummies(data[f], prefix=f"FE_{f}", drop_first=True).astype(float)
        dummies.append(dm)
        parts.extend(dm.columns)
        data = pd.concat([data, dm], axis=1)
    y = data[ctx.y]
    x = sm.add_constant(data[parts], has_constant="add")
    formula_hint = (
        f"qreg {ctx.y} {' '.join([*keys, *ctrls])}"
        + (f" i.{' i.'.join(fe_used)}" if fe_used else "")
    )

    kw: dict = {"q": q}
    if ctx.cluster:
        kw.update(cov_type="cluster", cov_kwds={"groups": data[ctx.cluster].to_numpy()})
    else:
        kw.update(cov_type="robust")
    try:
        res = sm.QuantReg(y, x).fit(**kw)
    except Exception as exc:  # noqa: BLE001 - 不收敛就只丢这一列
        print(f"[skip] {table_id}: 分位数回归失败 {str(exc)[:140]}")
        try:  # 聚类版偶尔不收敛，退回稳健标准误，至少把系数报出来
            res = sm.QuantReg(y, x).fit(q=q, cov_type="robust")
        except Exception:
            return None

    specs = _specs(ctx, keys, ctrls, None)
    present = {str(n) for n in res.params.index}
    specs = [sp for sp in specs if sp["match"].get("exact") in present]
    extra = {
        "formula": formula_hint,
        "vcov": f"cluster({ctx.cluster})" if ctx.cluster else "HC1",
        "fe": fe_used,
        "fe_not_absorbed": fe_skipped,
        "quantile": q,
        "estimator": "quantreg",
        "data_hash": ctx.data_hash,
        "outcome": ctx.label(ctx.y),
        "outcome_col": ctx.y,
    }
    try:
        payload = emit_estimate(
            table_id,
            res,
            specs,
            n=len(data),
            n_clusters=int(data[ctx.cluster].nunique()) if ctx.cluster else None,
            spec_id=col,
            extra=extra,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[skip] {table_id}: 分位数结果解析失败 {str(exc)[:140]}")
        return None
    if ((payload.get("terms") or {}).get("key") or {}).get("coef") is None:
        return None
    return payload


def robustness(ctx: Ctx) -> tuple[list[dict], list[dict]]:
    """按用户勾的清单逐项重估，返回 (成功的列, 跳过的项及原因)。

    第 (1) 列永远是基准，方便对照。单项失败只降级该列，不中断整篇论文的生成——
    "必做分析必成，可选分析尽力"是这个 harness 的基本约定。

    表头只放短标签（"替换因变量"），具体换成哪个指标写进 ``detail``，由表注列出。
    七八个长标签并排会把表格顶出版心，而缩到 ``\tiny`` 之后又没人看得清。
    """
    plan: list[dict] = [{"col": "c1", "label": "基准设定", "kind": "base", "detail": ""}]
    n = 2

    def add(label: str, kind: str, detail: str = "", **kw) -> None:
        nonlocal n
        plan.append({"col": f"c{n}", "label": label, "kind": kind, "detail": detail, **kw})
        n += 1

    for spec in ctx.design.robust_specs():
        kind = spec["kind"]
        if kind == "winsor":
            add("1%/99% 缩尾", "winsor", "对因变量与核心解释变量做 1%/99% 缩尾")
        elif kind == "alt":
            var = ctx.resolve(spec.get("var"))
            if var:
                add("替换因变量", "alt", f"因变量替换为{ctx.label(var)}", outcome=var)
        elif kind == "replace_key":
            var = ctx.resolve(spec.get("var"))
            if var:
                add("替换核心变量", "replace_key", f"核心解释变量替换为{ctx.label(var)}", keys=[var])
        elif kind == "lag":
            order = int(spec.get("order") or 1)
            # 标签必须跟着期数走：写死"滞后一期"而 detail 写 2 期，表头就和内容打架了
            add(f"滞后 {order} 期", "lag", f"核心解释变量滞后 {order} 期", order=order)
        elif kind == "subsample_year":
            add(
                "缩短区间",
                "subsample_year",
                f"样本限定在 {spec.get('year_min') or '起'}—{spec.get('year_max') or '止'} 年",
                year_min=spec.get("year_min"),
                year_max=spec.get("year_max"),
            )
        elif kind == "subsample":
            var, op, val = ctx.resolve(spec.get("var")), spec.get("op") or "==", spec.get("value")
            if var and val is not None:
                add("自定义子样本", "subsample", f"只保留{ctx.label(var)} {op} {val} 的观测",
                    var=var, op=op, value=val)
        elif kind == "iv":
            var = ctx.resolve(spec.get("var"))
            if var:
                add("2SLS", "iv", f"以{ctx.label(var)}为工具变量的两阶段最小二乘", instrument=var)
        elif kind == "weight":
            var = ctx.resolve(spec.get("var")) or ctx.weight
            if var and var in ctx.df.columns:
                add("加权估计", "weight", f"按{ctx.label(var)}加权", weight=var)
        elif kind == "quadratic":
            add("平方项", "quadratic",
                f"加入{ctx.label(ctx.keys[0])}的平方项，检验效应是否随取值变化")
        elif kind == "quantile":
            # 一个"分位数回归"选项摊成三列，和论文里的 25/50/75 对齐。
            # 一列一个 q，是为了让列名、样本量、指纹比对仍按"一列一个结果文件"的约定走。
            qs = spec.get("quantiles") or [0.25, 0.5, 0.75]
            for q in qs:
                # detail 只写"跑的是哪个分位"，不预先承诺"保留固定效应"——能不能吸收
                # 要看组数，等估完再按实际写进表注。
                add(f"{q:.0%} 分位", "quantile", f"分位数回归（q={q:g}）", q=float(q))

    made: list[dict] = []
    skipped: list[dict] = []
    trimmed = ctx.df.copy()
    # 缩尾这一步到底动了什么，逐列记下来：等会儿这一列和基准一模一样时，
    # 表注要能说"是 public 是 0/1 变量"还是"quality 两端本来就截断过了"，
    # 而不是含混的"没有新增信息"。
    winsor_bits: list[str] = []
    for col in [ctx.y, *ctx.keys]:
        # 0/1 变量不能缩尾：取值稀少的那个 1（本例 0.5%）会被 99 分位裁成 0，
        # 整列变成常数，核心系数直接被固定效应吸收，看起来像"缩尾这一步没跑"。
        if ctx.is_binary(col):
            winsor_bits.append(f"{ctx.label(col)} 是 0/1 变量")
            continue
        lo, hi = trimmed[col].quantile([0.01, 0.99])
        if not hi > lo:
            winsor_bits.append(f"{ctx.label(col)} 几乎没有变异")
            continue
        moved = int((trimmed[col].clip(lo, hi) != trimmed[col]).sum())
        trimmed[col] = trimmed[col].clip(lo, hi)
        if moved:
            winsor_bits.append(f"{ctx.label(col)} 改了 {moved} 个观测")
        else:
            # 1%/99% 分位正好压在最值上：原数据本身就在这个口径下截断过
            winsor_bits.append(f"{ctx.label(col)} 两端已在 1%/99% 处截断")

    def skip(p: dict, reason: str) -> None:
        """记下"为什么少了一列"。静默跳过最糟：用户会以为检验没生效。"""
        print(f"[skip] 稳健性 {p['label']}：{reason}")
        skipped.append({**p, "reason": reason})

    return_sig: tuple | None = None  # 基准列的指纹，用来识别"改了但没变"的列
    for p in plan:
        kind = p["kind"]
        kw: dict = {"fe": ctx.fe}
        data = None
        note = ""
        try:
            if kind == "winsor":
                data = trimmed
            elif kind == "alt":
                kw["outcome"] = p["outcome"]
                note = "因变量已替换，量级不能与基准直接比较"
            elif kind == "replace_key":
                kw["keys"] = p["keys"]
                note = "核心解释变量已替换，量级不能与基准直接比较"
            elif kind == "lag":
                if not (ctx.unit and ctx.time):
                    skip(p, "数据里没有可用的单位 id 与年份列，无法做组内滞后")
                    continue
                data = ctx.df.copy()
                col = ctx.keys[0]
                lagged = _lag_by_unit_year(ctx, data, col, p["order"])
                if lagged is None:
                    skip(p, f"{ctx.label(col)} 滞后 {p['order']} 期后可用样本不足")
                    continue
                data[f"{col}_lag"] = lagged
                data = data.dropna(subset=[f"{col}_lag"])
                kw["keys"] = [f"{col}_lag"]
                kw["key_label"] = f"{ctx.label(col)}（滞后 {p['order']} 期）"
            elif kind == "subsample_year":
                if not ctx.time:
                    skip(p, "没有识别出年份列")
                    continue
                data = ctx.df
                lo = p.get("year_min")
                hi = p.get("year_max")
                mask = pd.Series(True, index=data.index)
                if lo is not None:
                    mask &= data[ctx.time] >= lo
                if hi is not None:
                    mask &= data[ctx.time] <= hi
                data = data[mask]
                if len(data) < 100:
                    skip(p, f"指定区间内只有 {len(data)} 行")
                    continue
            elif kind == "subsample":
                series = ctx.df[p["var"]]
                op, val = p["op"], p["value"]
                try:
                    val = float(val)
                except (TypeError, ValueError):
                    pass
                ops = {
                    "==": lambda a, b: a == b, "!=": lambda a, b: a != b,
                    ">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b,
                    ">": lambda a, b: a > b, "<": lambda a, b: a < b,
                }
                if op not in ops:
                    skip(p, f"不认识的比较符 {op}")
                    continue
                data = ctx.df[ops[op](series, val)]
                if len(data) < 100:
                    skip(p, f"子样本只有 {len(data)} 行")
                    continue
            elif kind == "iv":
                kw["iv"] = p["instrument"]
                note = "2SLS 估计，系数解释为对依从者的局部平均效应"
            elif kind == "weight":
                kw["weights"] = p["weight"]
            elif kind == "quadratic":
                x = ctx.keys[0]
                if ctx.is_binary(x):
                    # 0/1 变量的平方就是它自己，加进去必然共线，pyfixest 会直接丢掉，
                    # 最后表现为"这一列和基准一模一样"。与其让用户猜，不如说明原因。
                    skip(p, f"核心解释变量 {ctx.label(x)} 是 0/1 变量，平方项与原变量完全相同")
                    continue
                data = ctx.df.copy()
                data["_x2"] = data[x] ** 2
                kw["extra_cols"] = ["_x2"]
                kw["extra_terms"] = [{
                    "term_id": "key2",
                    "label_zh": f"{ctx.label(x)} 的平方",
                    "match": {"exact": "_x2"},
                }]
                note = "平方项一并报告；平方项显著说明效应随核心变量取值变化"
            elif kind == "quantile":
                q = float(p["q"])
                payload = _fit_quantile(ctx, f"T4_{p['col']}", p["col"], q)
                if not payload:
                    skip(p, "分位数回归没有收敛或样本不足")
                    continue
                # 表注必须说实话：高基数固定效应没有进这一列，就不能让人以为进了
                dropped = (payload.get("extra") or {}).get("fe_not_absorbed") or []
                note = f"分位数回归，系数是第 {round(q * 100)} 百分位上的边际效应"
                if dropped:
                    names = "、".join(ctx.fe_label(f) for f in dropped)
                    note += f"；{names}组数过多、未纳入这一列"
                made.append({**p, "note": note, "n": int(payload.get("n") or 0)})
                continue

            payload = fit(ctx, f"T4_{p['col']}", p["col"], data=data, extra={"kind": kind}, **kw)
        except SystemExit as exc:
            # fit 在"系数被吸收/样本为空"时会 SystemExit——这是单项失败，不该带走整篇论文
            skip(p, str(exc))
            continue
        except Exception as exc:  # noqa: BLE001
            skip(p, f"{type(exc).__name__}: {exc}")
            continue
        if not payload:
            skip(p, "估计未返回结果")
            continue
        sig = _signature(payload)
        if kind == "base":
            return_sig = sig
            made.append({**p, "note": note, "n": int(payload.get("n") or 0)})
            continue
        # 改动后与基准一字不差，说明这一项实际什么都没改（典型：1%/99% 缩尾遇到
        # 本身就被截断过的变量，或者 0/1 变量），留着这列只会让人误以为做过检验。
        if return_sig is not None and sig == return_sig:
            reason = "与基准结果完全相同，这一列没有新增信息"
            if kind == "winsor" and winsor_bits:
                reason = "缩尾未改变任何观测：" + "；".join(winsor_bits)
            skip(p, reason)
            continue
        made.append({**p, "note": note, "n": int(payload.get("n") or 0)})
    return made, skipped


# --------------------------------------------------------------------- 选择性：双重差分


def _did_frame(ctx: Ctx) -> tuple[pd.DataFrame, str, str, int] | None:
    spec = ctx.design.did_spec
    treat = ctx.resolve(spec["treat"])
    policy = spec["policy_year"]
    if not treat: print("[skip] DID: 处理组指示列缺失或不在面板里"); return None
    if not ctx.time:
        print("[skip] DID: 找不到年份列，无法构造政策前后")
        return None
    df = ctx.df.dropna(subset=[treat, ctx.time]).copy()
    df["_post"] = (df[ctx.time] >= policy).astype(float)
    df["_did"] = df[treat] * df["_post"]
    return df, treat, "_did", policy


def did_static(ctx: Ctx) -> list[dict]:
    got = _did_frame(ctx)
    if not got:
        return []
    df, treat, dcol, policy = got
    if df[dcol].std() == 0:
        print("[skip] DID: 处理组在政策前后没有变化，无法识别")
        return []
    fe = list(ctx.fe)
    if ctx.time and ctx.time not in fe:
        fe.append(ctx.time)
    if ctx.unit and ctx.unit not in fe:
        fe.append(ctx.unit)
    label = f"{ctx.label(treat)}×政策后"
    made = []
    cols = [("c1", False)] if not ctx.ctrls else [("c1", False), ("c2", True)]
    for col, controls in cols:
        payload = fit(
            ctx, f"T7_{col}", col, fe=fe, data=df, keys=[dcol], controls=controls,
            key_label=label,
            extra={"role": "did", "policy_year": policy, "treat": ctx.label(treat)},
        )
        if payload:
            made.append({"col": col, "label": "(1) 静态 DID" if col == "c1" else "(2) 加控制变量",
                         "policy_year": policy, "treat": ctx.label(treat),
                         "event_window": ctx.design.did_spec["event_window"]})
    return made


def did_event(ctx: Ctx) -> dict | None:
    got = _did_frame(ctx)
    if not got:
        return None
    df, treat, dcol, policy = got
    K = ctx.design.did_spec["event_window"]
    rel = (df[ctx.time] - policy).clip(-K, K).astype(int)
    specs: list[dict] = []
    for k in range(-K, K + 1):
        if k == -1:  # 基期，省略
            continue
        name = f"ES_m{abs(k)}" if k < 0 else f"ES_p{k}"
        df[name] = ((rel == k) & (df[treat] == 1)).astype(float)
        if df[name].sum() == 0:
            continue
        specs.append({"term_id": name, "match": {"exact": name}})
    if not specs:
        print("[skip] 事件研究: 政策前后没有可用的相对期")
        return None
    fe = list(ctx.fe)
    if ctx.time and ctx.time not in fe:
        fe.append(ctx.time)
    if ctx.unit and ctx.unit not in fe:
        fe.append(ctx.unit)
    payload = fit(
        ctx, "T8", "es", fe=fe, data=df, keys=[], controls=False,
        extra_cols=[s["term_id"] for s in specs], extra_terms=specs, require_key=False,
        extra={"role": "event_study", "policy_year": policy},
    )
    if not payload:
        return None
    return {"policy_year": policy, "window": K, "terms": [s["term_id"] for s in specs]}


def did_placebo(ctx: Ctx, real: float | None) -> dict | None:
    """按单位随机重抽处理组，看真实系数落在分布里的什么位置。"""
    got = _did_frame(ctx)
    if not got:
        return None
    df, treat, dcol, policy = got
    draws = ctx.design.did_spec["placebo"]
    if not draws:
        return None
    if ctx.unit is None or df[ctx.unit].nunique() < 10:
        print("[skip] 安慰剂: 单位数太少或没有单位 id")
        return None
    if len(df) > 300_000:
        draws = min(draws, 30)  # 大样本每次重估都要秒级，硬降次数并在正文注明
    units = df[ctx.unit].unique()
    treated = df.loc[df[treat] == 1, ctx.unit].unique()
    if len(treated) == 0 or len(treated) >= len(units):
        print("[skip] 安慰剂: 处理组为空或覆盖全部单位")
        return None
    fe = list(ctx.fe)
    if ctx.time and ctx.time not in fe:
        fe.append(ctx.time)
    if ctx.unit and ctx.unit not in fe:
        fe.append(ctx.unit)
    fml = f"{ctx.y} ~ _did | {' + '.join(fe)}"
    rng = np.random.default_rng(20261108)
    betas: list[float] = []
    work = df.copy()
    for _ in range(draws):
        pick = rng.choice(units, len(treated), replace=False)
        work["_did"] = work[ctx.unit].isin(pick).astype(float) * work["_post"]
        try:
            model = pf.feols(fml, data=work, vcov={"CRV1": ctx.unit})
            betas.append(float(model.coef()["_did"]))
        except Exception:
            continue
    if len(betas) < 8:
        print(f"[skip] 安慰剂: 只有 {len(betas)} 次成功重估")
        return None
    arr = np.array(betas)
    p = float(np.mean(np.abs(arr) >= abs(real))) if real is not None else None
    emit_table(
        "F2",
        [{"beta": float(b)} for b in betas],
        columns=["beta"],
        caption="安慰剂检验：随机分配处理组的系数分布",
        extra={
            "real_beta": real,
            "p_value": p,
            "reps": len(betas),
            "sd_placebo": float(arr.std()),
            "mean_placebo": float(arr.mean()),
            "draws_requested": ctx.design.did_spec["placebo"],
        },
    )
    return {"reps": len(betas), "p_value": p, "sd": float(arr.std()), "mean": float(arr.mean()),
            "draws_requested": ctx.design.did_spec["placebo"]}


# --------------------------------------------------------------------- 主流程


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", required=True)
    ap.add_argument("--info", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--design", default=None, help="design.json；缺省从 info 重建一个最小设计")
    ap.add_argument(
        "--components", default=None,
        help="逗号分隔的组件 id（C1..C7）；只跑这些组件。缺省全跑，行为与旧版一致。",
    )
    args = ap.parse_args()

    os.environ["ECONLAB_RESULT_DIR"] = args.out
    info = json.loads(Path(args.info).read_text(encoding="utf-8"))
    design = Design.load(Path(args.design)) if args.design and Path(args.design).exists() else Design()
    if not design.key:
        # 兼容：只给了 info 的旧调用方式
        design.outcome = info["labels"].get(info["resolved"]["outcome"])
        design.key = [info["labels"][c] for c in info["resolved"]["key"]]
        design.controls = [info["labels"][c] for c in info["resolved"]["controls"]]
        design.fe = [info["labels"][c] for c in info["resolved"]["fe"]]

    # 组件选择：中枢给清单，估计层只按清单执行。不传 = 全跑（旧行为）。
    # 这里不重新推导依赖——依赖闭包由 orchestrator.resolve 算好传进来，
    # 估计层只负责"清单里有/没有"，避免两处规则不一致。
    if args.components is None:
        active = {"C7", "C1", "C2", "C3", "C4", "C5", "C6"}
    else:
        active = {c.strip() for c in args.components.split(",") if c.strip()}
        unknown = active - {"C7", "C1", "C2", "C3", "C4", "C5", "C6"}
        if unknown:
            raise SystemExit("未知组件：" + "、".join(sorted(unknown)))
    ran: list[str] = []
    skipped: list[dict] = []

    ctx = Ctx(Path(args.panel), info, design)
    print(
        f"[generic] y={ctx.label(ctx.y)} key={[ctx.label(k) for k in ctx.keys]} "
        f"controls={[ctx.label(c) for c in ctx.ctrls]} fe={[ctx.label(f) for f in ctx.fe]} "
        f"cluster={ctx.label(ctx.cluster)} N={len(ctx.df)}"
    )
    print(f"[generic] 组件清单：{','.join(sorted(active))}")

    # -- 描述统计 C7 ---------------------------------------------------------
    if "C7" in active:
        describe(ctx)
        ran.append("C7")
    else:
        skipped.append({"id": "C7", "reason": "not_requested"})

    # -- 基准 C1 -------------------------------------------------------------
    # C1 是参照底座：即使单跑 C3/C4/C5，中枢也会把它补进 active。
    # 这里若仍没有 C1（例如调用方硬传 --components C3），明确报错而不是
    # 拿一个空基准继续写表——否则异质性表没有参照口径，结果不可解释。
    if "C1" in active:
        t2 = main_table(ctx)
        if not t2:
            raise SystemExit("基准回归一列都没跑出来：请检查变量是否共线或样本是否为空")
        emit_check("generic_main_table", True, f"主设定 T2_{t2[-1]['col']}")
        ran.append("C1")
    else:
        t2 = []
        skipped.append({"id": "C1", "reason": "not_requested"})

    # -- 选择性 -------------------------------------------------------------
    # 这一层任何一块出错都只让对应的表/节消失，不能让整篇论文失败：
    # 用户勾了 5 项可选分析，其中 1 项在他这份数据上做不了，结果应该是"4 项 + 一句说明"，
    # 而不是"0 篇论文"。
    def guarded(name: str, fn, default):
        try:
            return fn()
        except SystemExit as exc:
            print(f"[skip] {name} 未生成：{exc}")
        except Exception as exc:  # noqa: BLE001
            print(f"[skip] {name} 未生成：{type(exc).__name__}: {exc}")
            traceback.print_exc()
        return default

    t9, t3, t3_skipped, t4, t4_skipped, t6 = [], [], [], [], [], []
    if "C2" in active:
        t9 = guarded("推断口径比较", lambda: vcov_compare(ctx), [])
        ran.append("C2")
    else:
        skipped.append({"id": "C2", "reason": "not_requested"})
    if "C3" in active:
        t3, t3_skipped = guarded("异质性分析", lambda: heterogeneity(ctx), ([], []))
        ran.append("C3")
    else:
        skipped.append({"id": "C3", "reason": "not_requested"})
    if "C4" in active:
        t4, t4_skipped = guarded("稳健性检验", lambda: robustness(ctx), ([], []))
        ran.append("C4")
    else:
        skipped.append({"id": "C4", "reason": "not_requested"})
    if "C5" in active:
        t6 = guarded("中介机制检验", lambda: mechanism(ctx), [])
        ran.append("C5")
    else:
        skipped.append({"id": "C5", "reason": "not_requested"})

    did = ctx.design.did_spec
    t7: list[dict] = []
    t8: dict | None = None
    f2: dict | None = None
    if "C6" in active:
        if did["enabled"]:
            t7 = guarded("DID 静态估计", lambda: did_static(ctx), [])
            t8 = guarded("DID 事件研究", lambda: did_event(ctx), None)
            real = None
            if t7:
                # 安慰剂重估时不含控制变量，参照系数取同样不含控制变量的第 (1) 列，
                # 否则比较的两边设定不一致，p 值没有意义
                try:
                    payload = json.loads((Path(args.out) / f"T7_{t7[0]['col']}.json").read_text(encoding="utf-8"))
                    real = ((payload.get("terms") or {}).get("key") or {}).get("coef")
                except Exception:
                    real = None
            f2 = guarded("安慰剂检验", lambda: did_placebo(ctx, real), None)
        else:
            skipped.append({"id": "C6", "reason": "did_not_enabled"})
        ran.append("C6")
    else:
        skipped.append({"id": "C6", "reason": "not_requested"})

    # 主设定取"带固定效应且按设计聚类"的那一列；加权列只是附加检验，
    # 直接取最后一列会让后文所有"基准系数"都变成加权口径。
    # 单模块模式可能没跑 C1（非法调用），此时没有主设定，留空而不是越界。
    main_col = next((p["col"] for p in t2 if p.get("cluster")), t2[-1]["col"]) if t2 else None
    # 平方项是"多出来的一行"，不在 ctx.keys 里，必须显式插进行序，
    # 否则估计结果有、表里却没有这一行（用户会以为平方项没跑）。
    term_order = ctx.term_order()
    term_labels = {sp["term_id"]: sp["label_zh"] for sp in _specs(ctx, ctx.keys, ctx.ctrls)}
    if any((r.get("kind") == "quadratic") for r in (ctx.design.robust or [])) and not ctx.is_binary(ctx.keys[0]):
        term_order.insert(len(ctx.keys), "key2")
        term_labels["key2"] = f"{ctx.label(ctx.keys[0])} 的平方"

    plan = {
        "main_col": main_col,
        "t2": t2,
        "t3": t3,
        "t3_skipped": t3_skipped,
        "t4": t4,
        "t4_skipped": t4_skipped,
        "t9": t9,
        "t6": t6,
        "t7": t7,
        "t8": t8,
        "f2": f2,
        "has_het": bool(t3),
        "has_rob": len(t4) > 1,
        "has_mech": bool(t6),
        "has_did": bool(t7),
        "has_t9": bool(t9),
        "alt_outcome": ctx.label(ctx.alt) if ctx.alt else None,
        "weight": ctx.label(ctx.weight) if ctx.weight else None,
        "cluster": ctx.label(ctx.cluster) or None,
        "cluster_default": ctx.cluster_default,
        "time": ctx.label(ctx.time) if ctx.time else None,
        "fe": [ctx.label(f) for f in ctx.fe],
        "outcome": ctx.label(ctx.y),
        "key": [ctx.label(k) for k in ctx.keys],
        "controls": [ctx.label(c) for c in ctx.ctrls],
        "groups": list(dict.fromkeys(b["group"] for b in t3)) if t3 else [ctx.label(g) for g in ctx.groups],
        "mediators": [ctx.label(m) for m in ctx.mediators],
        "did_policy_year": did["policy_year"] if did["enabled"] else None,
        "term_order": term_order,
        "term_labels": term_labels,
    }
    (Path(args.out) / "_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    # 执行回执落盘：本次真正调动了哪些组件、跳过哪些。写作层与前端都读这份，
    # 不靠"哪些表存在"反推——那是猜测，不是记录。
    (Path(args.out) / "components.json").write_text(
        json.dumps({"requested": sorted(active), "ran": ran, "skipped": skipped}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"[generic] 完成：基准 {len(t2)} 列，异质性 {len(t3)} 列，稳健性 {len(t4)} 列"
        + (f"，机制 {len(t6)} 个中介" if t6 else "")
        + (f"，DID {len(t7)} 列" if t7 else "")
        + (f"，主设定 T2_{plan['main_col']}" if plan["main_col"] else "，无基准设定")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
