"""命令行入口：按主题检索文献 → 接核验器 → 输出可粘贴的 bibitem 候选。

完整流水线（检索结果自动送入 verify.py 核验，只把 verified 的条目写进候选 bibliography）：

    python scripts/search_references.py --topics "产学研合作 创新质量" "absorptive capacity"
    python scripts/search_references.py --run runs/<id>              # 从 study/design 自动抽主题
    python scripts/search_references.py --topics "..." --out runs/<id>/paper/candidates --per-topic 8

输出：
    <out>.json          检索命中 + 核验结果
    <out>.md            可读对照表
    <out>.bib.tex       核验通过的候选 bibliography，可直接替换 main.tex 的 REFERENCES
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from econlab.literature import (  # noqa: E402
    SearchHit,
    hits_to_bibliography,
    search_topics,
    topics_from_run,
    verify_bibliography,
)

STATUS_LABEL = {
    "verified": "匹配",
    "suspect": "疑似不符",
    "not_found": "未找到",
    "unverified": "未能核验",
}


def _markdown(rows: list[dict]) -> str:
    lines = [
        "# 文献检索与核验结果",
        "",
        "> 流程：按主题检索候选 → 逐条核验元数据 → 只把「匹配」的条目写入 .bib.tex 候选。",
        "> 核验只验证条目存在且元数据对得上，不验证正文观点是否真出自该文献。",
        "",
        "| 建议 key | 状态 | 年份 | 标题 | 期刊 | 被引 | 检索主题 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        h = r["hit"]
        v = r["verify"]
        title = h.entry.title[:55].replace("|", "\\|")
        journal = h.entry.journal[:30].replace("|", "\\|")
        status = STATUS_LABEL.get(v["status"], v["status"])
        lines.append(
            f"| `{h.generated_key}` | {status} | {h.entry.year} | {title} | {journal} | "
            f"{h.cited_by} | {h.topic[:28]} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="按主题检索文献并接核验器")
    ap.add_argument("--topics", nargs="+", help="检索主题列表（中文主题在 OpenAlex 召回有限）")
    ap.add_argument("--run", help="运行目录，从中自动抽取 study/design 主题")
    ap.add_argument("--out", help="输出前缀；默认 runs/<最新>/paper/candidates")
    ap.add_argument("--cache", help="检索缓存 JSON 路径")
    ap.add_argument("--per-topic", type=int, default=5, help="每主题候选数（默认 5）")
    ap.add_argument("--no-crossref", action="store_true", help="仅用 OpenAlex")
    args = ap.parse_args()

    if args.topics:
        topics = args.topics
    elif args.run:
        topics = topics_from_run(args.run)
    else:
        runs = sorted((ROOT / "runs").glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not runs:
            raise SystemExit("未找到 run 目录，请用 --topics 或 --run 指定。")
        topics = topics_from_run(runs[0])
    if not topics:
        raise SystemExit("未抽取到任何检索主题，请用 --topics 指定。")

    print(f"[search] {len(topics)} 个主题：{topics[:3]}{' ...' if len(topics) > 3 else ''}")
    hits = search_topics(
        topics,
        per_topic=args.per_topic,
        cache_path=args.cache,
        use_crossref=not args.no_crossref,
    )
    print(f"[search] 去重后 {len(hits)} 条候选，接核验器…")

    report = verify_bibliography([h.entry for h in hits], use_crossref=not args.no_crossref)
    status_by_key = {r["key"]: r for r in report.results}

    rows = [{"hit": h, "verify": status_by_key.get(h.entry.key, {"status": "unverified"})} for h in hits]
    verified_hits = [h for h in hits if status_by_key.get(h.entry.key, {}).get("status") == "verified"]

    out = Path(args.out) if args.out else (ROOT / "runs" / sorted(
        (ROOT / "runs").glob("*/"), key=lambda p: p.stat().st_mtime, reverse=True
    )[0] / "paper" / "candidates")
    out.parent.mkdir(parents=True, exist_ok=True)

    import json

    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "topics": topics,
                "hits": [h.to_dict() for h in hits],
                "verification": report.to_dict(),
                "verified_keys": [h.entry.key for h in verified_hits],
            },
            ensure_ascii=False, indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    out.with_suffix(".md").write_text(_markdown(rows), encoding="utf-8")
    bib_path = Path(str(out) + ".bib.tex")
    bib_path.write_text(hits_to_bibliography(verified_hits), encoding="utf-8")

    counts = report.summary
    print(f"[verify] 匹配 {counts['verified']} / 疑似 {counts['suspect']} / "
          f"未找到 {counts['not_found']} / 未能核验 {counts['unverified']}")
    print(f"[out] {out.with_suffix('.json')}")
    print(f"[out] {out.with_suffix('.md')}")
    print(f"[out] {bib_path}（{len(verified_hits)} 条核验通过）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
