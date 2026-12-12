"""命令行入口：核验论文参考文献并输出 JSON + Markdown 对照报告。

用法（cmd / PowerShell / bash 通用）：
    python scripts/verify_references.py
    python scripts/verify_references.py --tex runs/xxx/paper/main.tex --out runs/xxx/paper/reference_verification
    python scripts/verify_references.py --no-crossref --cache runs/xxx/paper/.ref_cache.json

不传参数时自动定位 runs/ 下最新的 paper/main.tex。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from econlab.literature import parse_bibliography, verify_bibliography, write_report  # noqa: E402

STATUS_LABEL = {
    "verified": "匹配",
    "suspect": "疑似不符",
    "not_found": "未找到",
    "unverified": "未能核验",
}


def _latest_tex() -> Path:
    runs = ROOT / "runs"
    candidates = sorted(runs.glob("*/paper/main.tex"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise SystemExit("未找到任何 runs/*/paper/main.tex，请用 --tex 指定。")
    return candidates[0]


def _markdown(report) -> str:
    s = report.summary
    lines = [
        "# 参考文献核验报告",
        "",
        f"生成时间：{report.generated_at}",
        "",
        f"共 {s['total']} 条：匹配 {s['verified']} · 疑似不符 {s['suspect']} · "
        f"未找到 {s['not_found']} · 未能核验 {s['unverified']}。",
        "",
        "> 核验范围：条目是否存在、元数据（年份/作者/期刊/卷期页）是否对得上。"
        "不判断正文观点是否真的出自该文献。",
        "",
        "| 键 | 状态 | 年份 | 标题 | 匹配源 | 说明 |",
        "|---|---|---|---|---|---|",
    ]
    for r in report.results:
        status = STATUS_LABEL.get(r["status"], r["status"])
        title = r.get("title", "")[:60].replace("|", "\\|")
        detail = r.get("reason", "")
        if r.get("checks"):
            bad = [k for k, v in r["checks"].items() if v == "mismatch"]
            if bad:
                detail = (detail + " " if detail else "") + "字段不符：" + ",".join(bad)
        if r.get("best_title") and r["status"] == "not_found":
            detail += (f"｜库中最接近：{r['best_title'][:40]}（{r.get('best_year','')}，相似度 "
                       f"{r.get('similarity','')}）")
        detail = detail[:160].replace("|", "\\|")
        lines.append(
            f"| `{r['key']}` | {status} | {r.get('year','')} | {title} | "
            f"{r.get('source','—')} | {detail} |"
        )
    if report.notes:
        lines += ["", "## 降级记录", ""]
        lines += [f"- {n}" for n in report.notes]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="核验论文参考文献元数据")
    ap.add_argument("--tex", help="main.tex 路径；默认取 runs/ 下最新")
    ap.add_argument("--out", help="输出前缀（生成 .json 与 .md）；默认与 main.tex 同目录")
    ap.add_argument("--cache", help="缓存 JSON 路径（命中则跳过网络）")
    ap.add_argument("--no-crossref", action="store_true", help="仅用 OpenAlex，不降级到 Crossref")
    args = ap.parse_args()

    tex = Path(args.tex) if args.tex else _latest_tex()
    if not tex.exists():
        raise SystemExit(f"文件不存在：{tex}")
    entries = parse_bibliography(tex.read_text(encoding="utf-8"))
    if not entries:
        raise SystemExit(f"未在 {tex} 中解析到 bibliography 条目。")

    report = verify_bibliography(
        entries,
        cache_path=args.cache,
        use_crossref=not args.no_crossref,
    )
    prefix = Path(args.out) if args.out else tex.parent / "reference_verification"
    json_path = write_report(report, str(prefix) + ".json")
    md_path = Path(str(prefix) + ".md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(_markdown(report), encoding="utf-8")

    s = report.summary
    print(f"核验完成：{s['total']} 条 → 匹配 {s['verified']} / 疑似不符 {s['suspect']} / "
          f"未找到 {s['not_found']} / 未能核验 {s['unverified']}")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
