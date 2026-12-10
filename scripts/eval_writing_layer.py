"""用 econlab 自己的写作层跑 benchmark 的 text 族用例，对比裸 LLM 重写。

目的：评测自带的 llm_writer.py 是裸 prompt 重写，绕过 src/econlab/writing/。
这里直接调用 make_writer()，检验写作层在"意义保全 / 数字保真 / 自然度"上
相对裸重写与原始文本的表现。

用法：
  .venv/Scripts/python.exe scripts/eval_writing_layer.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "benchmark"))

from econlab.study import Study  # noqa: E402
from econlab.writing.contracts import SourcePolicy  # noqa: E402
from econlab.writing.writer import make_writer  # noqa: E402

import graders as G  # noqa: E402
import rules as R  # noqa: E402

CASES = ROOT / "tests" / "benchmark" / "cases" / "text.jsonl"
NUM3 = re.compile(r"-?\d+\.\d+")


def load_cases() -> list[dict]:
    return [json.loads(l) for l in CASES.read_text(encoding="utf-8").splitlines() if l.strip()]


def numeric_retention(source: str, out: str) -> tuple[int, int]:
    """源文里的核心数字，有多少在改写稿里仍然出现（3 位小数等价）。"""
    src = {f"{float(x):.3f}" for x in NUM3.findall(source)}
    dst = {f"{float(x):.3f}" for x in NUM3.findall(out)}
    hit = sum(1 for x in src if x in dst)
    return hit, len(src)


def ai_tell(text: str) -> int:
    """复用写作层的反 AI 腔评分器，给改写稿打 AI 味分。"""
    from econlab.writing import anti_ai

    try:
        report = anti_ai.audit(text)
    except Exception:  # noqa: BLE001
        return -1
    return int(report.get("score", -1))


def main() -> int:
    cases = load_cases()
    positives = [c for c in cases if c.get("should_pass")]
    writer = make_writer()
    if writer is None:
        print("未配置 LLM 密钥，无法启用写作层")
        return 2

    study = Study(has_truth=False)
    policy = SourcePolicy.for_study(study)

    rows = []
    for case in positives:
        source = str((case.get("input") or {}).get("source_text") or "")
        if not source:
            continue
        label = case.get("section") or "引言"
        result = writer({label: source}, study, {})
        out = result.sections.get(label, source)
        hit, total = numeric_retention(source, out)
        rev = next((r for r in result.revisions if r.section == label), None)
        rows.append({
            "case_id": case["case_id"],
            "section": label,
            "changed": bool(rev.changed) if rev else (out != source),
            "note": (rev.note if rev else "")[:120],
            "numeric_hit": hit,
            "numeric_total": total,
            "numeric_rate": round(hit / total, 3) if total else 1.0,
            "ai_tell": ai_tell(out),
            "len_src": len(source),
            "len_out": len(out),
            "must_include_ok": all(
                str(m) in out for m in (case.get("expected") or {}).get("must_include") or []
            ),
        })
        note = rows[-1]["note"]
        print(f"{case['case_id']}  改写={'Y' if rows[-1]['changed'] else 'N'}  "
              f"数字保留={hit}/{total}  must_include={'OK' if rows[-1]['must_include_ok'] else 'MISS'}  "
              f"AI味={rows[-1]['ai_tell']}  {rows[-1]['len_src']}->{rows[-1]['len_out']}字"
              + (f"  [{note}]" if note else ""))

    changed = [r for r in rows if r["changed"]]
    kept = [r for r in rows if not r["changed"]]
    print("\n=== 汇总 ===")
    print(f"用例 {len(rows)} 条；改写 {len(changed)} 条，回退保留原稿 {len(kept)} 条")
    if changed:
        rate = sum(r["numeric_rate"] for r in changed) / len(changed)
        ai = [r["ai_tell"] for r in changed if r["ai_tell"] >= 0]
        print(f"改写稿数字保留率均值 {rate:.3f}（最低 {min(r['numeric_rate'] for r in changed):.3f}）")
        if ai:
            print(f"改写稿 AI 味分均值 {sum(ai)/len(ai):.1f}（最低 {min(ai)}）")
        miss = [r["case_id"] for r in changed if not r["must_include_ok"]]
        print(f"must_include 缺失：{miss or '无'}")

    out_path = ROOT / "tests" / "benchmark" / "reports" / "writing_layer_text.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n明细写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
