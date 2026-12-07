"""Two figures that a referee would expect: the event-study path and the placebo
distribution.

Both read the same ``results/*.json`` the tables read, so a figure can never show
a number the tables do not have. Chinese labels need an explicit font -- the
matplotlib default has no CJK glyphs and silently renders tofu boxes.
"""

from __future__ import annotations

import json
from pathlib import Path

CJK_FONTS = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC", "SimSun"]

BLUE = "#1f4e79"
RED = "#b03a2e"
GREY = "#8a8a8a"


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = CJK_FONTS
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.edgecolor"] = "#4d4d4d"
    plt.rcParams["axes.linewidth"] = 0.8
    return plt


def _k_of(term: str) -> int:
    return -int(term[4:]) if term.startswith("ES_m") else int(term[4:])


def event_study(results_dir: Path, out_path: Path, spec: str = "T4_c2") -> dict:
    plt = _mpl()
    result = json.loads((results_dir / f"{spec}.json").read_text(encoding="utf-8"))
    terms = {k: v for k, v in result["terms"].items() if k.startswith("ES_")}
    ks = sorted(_k_of(t) for t in terms)

    coefs, los, his = [], [], []
    for k in ks:
        row = terms["ES_m%d" % abs(k) if k < 0 else f"ES_p{k}"]
        coefs.append(row["coef"])
        los.append(row.get("ci_lo") if row.get("ci_lo") is not None else row["coef"] - 1.96 * row["se"])
        his.append(row.get("ci_hi") if row.get("ci_hi") is not None else row["coef"] + 1.96 * row["se"])

    # insert the omitted base period at zero so the path is visually connected
    ks_all = ks + [-1]
    coefs_all = coefs + [0.0]
    los_all = los + [0.0]
    his_all = his + [0.0]
    order = sorted(range(len(ks_all)), key=lambda i: ks_all[i])

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=220)
    xs = [ks_all[i] for i in order]
    ys = [coefs_all[i] for i in order]
    ylo = [los_all[i] for i in order]
    yhi = [his_all[i] for i in order]
    ax.axhline(0, color=GREY, lw=0.8, ls="-")
    ax.axvline(-0.5, color=GREY, lw=0.8, ls="--")
    ax.errorbar(
        xs,
        ys,
        yerr=[[y - l for y, l in zip(ys, ylo)], [h - y for y, h in zip(ys, yhi)]],
        fmt="o",
        ms=4,
        color=BLUE,
        ecolor=BLUE,
        elinewidth=1.0,
        capsize=2.5,
    )
    ax.set_xlabel("相对政策实施年份（$k$，$-1$ 为基准期）")
    ax.set_ylabel("系数估计值")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(x) for x in xs])
    ax.grid(axis="y", color="#e5e5e5", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {"ks": xs, "coef": ys, "ci_lo": ylo, "ci_hi": yhi, "spec": spec}


def placebo(results_dir: Path, out_path: Path) -> dict:
    plt = _mpl()
    data = json.loads((results_dir / "F2.json").read_text(encoding="utf-8"))
    betas = [r["beta"] for r in data["rows"]]
    extra = data.get("extra") or {}
    real = extra.get("real_beta")
    p_value = extra.get("p_value")

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=220)
    ax.hist(betas, bins=40, color="#9db8d2", edgecolor="white", linewidth=0.6)
    if real is not None:
        ax.axvline(real, color=RED, lw=1.4)
        ax.annotate(
            f"实际估计值 {real:.3f}",
            xy=(real, ax.get_ylim()[1] * 0.86),
            xytext=(-6, 0),
            textcoords="offset points",
            ha="right",
            color=RED,
            fontsize=9.5,
        )
    ax.set_xlabel("随机分配处理组后估计的系数")
    ax.set_ylabel("频数")
    if p_value is not None:
        ax.set_title(f"置换检验：{int(extra.get('reps', 0))} 次随机分配，经验 $p$ 值 = {p_value:.3f}", fontsize=10.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#eeeeee", lw=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {"real": real, "p_value": p_value, "reps": extra.get("reps"), "sd": extra.get("sd_placebo")}


def coefplot(results_dir: Path, out_path: Path, specs: list[tuple[str, str]], term: str = "key",
             xlabel: str = "核心解释变量系数（95% 置信区间）") -> dict:
    """跨设定的系数图：同一系数在不同列里是否稳定，一眼能看出来。"""
    plt = _mpl()
    labels, coefs, los, his = [], [], [], []
    for spec, label in specs:
        path = results_dir / f"{spec}.json"
        if not path.exists():
            continue
        row = (json.loads(path.read_text(encoding="utf-8")).get("terms") or {}).get(term)
        if not row or row.get("coef") is None:
            continue
        labels.append(label)
        coefs.append(row["coef"])
        los.append(row.get("ci_lo") if row.get("ci_lo") is not None else row["coef"] - 1.96 * row["se"])
        his.append(row.get("ci_hi") if row.get("ci_hi") is not None else row["coef"] + 1.96 * row["se"])
    if not coefs:
        raise ValueError("coefplot: 没有可用的系数")

    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(coefs) + 1.5), dpi=220)
    ys = list(range(len(coefs)))[::-1]
    ax.axvline(0, color=GREY, lw=0.8, ls="-")
    ax.errorbar(
        coefs,
        ys,
        xerr=[[c - l for c, l in zip(coefs, los)], [h - c for c, h in zip(coefs, his)]],
        fmt="o",
        ms=4.5,
        color=BLUE,
        ecolor=BLUE,
        elinewidth=1.1,
        capsize=2.5,
    )
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e5e5e5", lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return {"labels": labels, "coef": coefs, "ci_lo": los, "ci_hi": his}
