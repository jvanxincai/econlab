"""验收脚本：只用真实 LLM 改写「文献述评 / 理论分析与研究假设」两节。

- 走 writer 生产接口（含结构 mask、文献检索工具、保真门禁）。
- 端点/模型取代码默认值（DeepSeek flash）；key 从环境 LLM_API_KEY 读取。
- 打印改写前后对照 + 新补 bibitem，供人工验收；不写回 main.tex，不编译。
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # econlab/ 根目录
sys.path.insert(0, str(ROOT / "src"))

from econlab.report.manuscript_generic import Study  # noqa: E402
from econlab.writing.integrate import (  # noqa: E402
    mask_blocks, split_sections, unmask_blocks,
)
from econlab.writing.writer import make_writer  # noqa: E402

RUN = ROOT / "runs" / "20261210-201500"
TEX = RUN / "paper" / "main.tex"
TARGETS = ("文献述评", "理论分析与研究假设")


def load_study():
    import json
    data = json.loads((RUN / "study.json").read_text(encoding="utf-8"))
    return Study(**data)


def main() -> int:
    os.environ.pop("EVAL_LLM_BASE_URL", None)
    os.environ.pop("EVAL_GEN_MODEL", None)
    os.environ.pop("EVAL_LLM_MODEL", None)
    # 关键：默认端点已切到 DeepSeek，但环境里的 LLM_API_KEY 仍是旧硅基 key；
    # 验收用调用方通过 ds_key 参数或环境变量注入的 DeepSeek key。
    ds_key = os.environ.pop("DS_API_KEY", None)
    if ds_key:
        os.environ["LLM_API_KEY"] = ds_key

    tex = TEX.read_text(encoding="utf-8")
    spans = split_sections(tex)
    study = load_study()
    plan_path = RUN / "results" / "_plan.json"
    plan = {}
    if plan_path.exists():
        import json
        plan = json.loads(plan_path.read_text(encoding="utf-8"))

    writer = make_writer(enabled=True)
    if writer is None:
        print("[FATAL] 无可用密钥，writer=None")
        return 2
    print(f"[INFO] writer.model={getattr(writer, 'model', '?')}")

    masked: dict[str, str] = {}
    blocks_map: dict[str, list[str]] = {}
    originals: dict[str, str] = {}
    for label in TARGETS:
        s, e = spans[label]
        originals[label] = tex[s:e].strip()
        m, blocks = mask_blocks(originals[label])
        masked[label] = m + "%%REF%%" + "\n\n%%SEP%%\n\n".join(blocks)
        blocks_map[label] = blocks

    all_labels = set(re.findall(r"\\label\{([^}]*)\}", tex))

    # deepseek-flash 偶发极短响应触发「输出过短回退」；整体重试直到两节都成功，
    # 最多 4 次，避免小模型抖动导致验收不完整。每次重试都用同一初稿、无副作用。
    result = None
    for attempt in range(1, 5):
        result = writer(masked, study, plan, all_labels=all_labels)
        ok = {rev.section for rev in result.revisions if rev.changed}
        print(f"[INFO] attempt={attempt} changed={sorted(ok)}")
        if all(t in ok for t in TARGETS):
            break
    print(f"[INFO] used_llm={result.used_llm} changed={len(result.sections)}")

    rev_by_section = {rev.section: rev for rev in result.revisions}
    for label in TARGETS:
        print("\n" + "=" * 72)
        print(f"### {label} —— 改写后")
        print("=" * 72)
        if label in result.sections and rev_by_section.get(label) and rev_by_section[label].changed:
            restored = unmask_blocks(result.sections[label], blocks_map[label])
            print(restored)
        else:
            note = rev_by_section[label].note if label in rev_by_section else "未改写"
            print(f"(门禁未通过改写，保留原稿：{note})")

    print("\n" + "=" * 72)
    print("### 新补 bibitem")
    print("=" * 72)
    for key, bib in (getattr(result, "new_bibitems", {}) or {}).items():
        print(f"- {key}: {bib[:120]}")

    print("\n" + "=" * 72)
    print("### 保真门禁 findings")
    print("=" * 72)
    for rev in result.revisions:
        print(f"- {rev.section}: changed={rev.changed} chars={rev.chars_before}->{rev.chars_after} note={rev.note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
