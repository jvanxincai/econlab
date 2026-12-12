"""生成层：让大模型现场重写论文章节，而非使用确定性模板文字。

只在 run_eval.py 的 `--llm-write` 模式下启用。正例文本题的候选文本也改用
模型现场生成的版本；负例保留固定缺陷文案，继续测试门禁能否抓错。
"""

from __future__ import annotations

import copy
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from graders import Artifacts, _match_section

TARGET_SECTIONS = ["摘要", "引言", "文献述评", "数据与变量", "实证策略",
                   "基准结果", "稳健性检验", "结论"]

PROMPT = (
    "你是中文经济学论文写作者。把下面这一节初稿改写成符合标准期刊论文体例的正文。\n"
    "硬性要求：\n"
    "1. 保留初稿中的全部数字（含三位小数）、变量名与 LaTeX 命令，不得改动或新增数字；\n"
    "2. 不要添加「解读：」「分析：」「建议：」等批注式表达；\n"
    "3. 不要编造文献引用；\n"
    "4. 只输出改写后的正文，不要标题、解释或代码围栏。\n\n"
    "初稿：\n{text}"
)


def _clean(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:markdown|latex|tex)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def make_llm_writer() -> Callable[[int, Artifacts, list[dict]], tuple[Artifacts, list[dict]]] | None:
    """返回 (trial, art, cases) -> (新 art, 新 cases)；无密钥时返回 None。"""
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("EVAL_GEN_MODEL") or os.environ.get("EVAL_LLM_MODEL", "deepseek-flash")
    temperature = float(os.environ.get("EVAL_GEN_TEMPERATURE", "0.7"))
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not key:
        return None

    def _call(section: str, source: str) -> str:
        import httpx

        body = {"model": model, "temperature": temperature, "max_tokens": 1600,
                "messages": [{"role": "user", "content": PROMPT.format(text=source[:3200])}]}
        # DeepSeek 推理模型需关 thinking，否则 token 耗尽在思维链、正文为空
        if "api.deepseek.com" in base:
            body["thinking"] = {"type": "disabled"}
        resp = httpx.post(
            base.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=body,
            timeout=120, trust_env=False,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        out = _clean(content)
        # 模型偷懒/拒绝时回退到初稿，避免把空文本塞进产物
        return out if len(out) >= 80 else source

    def writer(trial: int, art: Artifacts, cases: list[dict]) -> tuple[Artifacts, list[dict]]:
        jobs: list[tuple[str, str]] = []
        for label in TARGET_SECTIONS:
            key_name = next((k for k in art.sections if _match_section(k, label)), None)
            if key_name:
                jobs.append((label, art.sections[key_name]))
        # 章节之间无依赖，并行请求；8 路并发把串行 4 分钟压到约 30 秒
        with ThreadPoolExecutor(max_workers=min(8, len(jobs) or 1)) as pool:
            results = list(pool.map(lambda job: _call(*job), jobs))
        generated: dict[str, str] = dict(zip((j[0] for j in jobs), results))

        # 用生成文本替换 sections 与 all_text，让 claim_trace/structure 评的是模型产物
        sections = dict(art.sections)
        for label, text in generated.items():
            key_name = next((k for k in sections if _match_section(k, label)), None)
            if key_name:
                sections[key_name] = text
        table_text = art.all_text[len(art.main_tex):].lstrip("\n")
        main_tex = art.main_tex
        for label, text in generated.items():
            key_name = next((k for k in art.sections if _match_section(k, label)), None)
            if key_name and art.sections[key_name] in main_tex:
                main_tex = main_tex.replace(art.sections[key_name], text, 1)
        new_art = Artifacts(
            results_dir=art.results_dir, paper_dir=art.paper_dir,
            main_tex=main_tex,
            all_text=main_tex + "\n" + "\n".join(generated.values()) + "\n" + table_text,
            sections=sections, claims=list(art.claims), references_text=sections.get("参考文献", ""),
        )

        # 正例文本题：用模型重写该 case 自己的 source_text（不是按章节名另取），
        # 保证 must_include 的数字来源一致；负例保留缺陷原文以测试门禁。
        source_cache: dict[str, str] = {}

        def rewrite(source: str) -> str:
            if source not in source_cache:
                source_cache[source] = _call("改写", source)
            return source_cache[source]

        sources = {case.get("input", {}).get("source_text", "")
                   for case in cases
                   if case.get("family") == "text" and case.get("should_pass")}
        with ThreadPoolExecutor(max_workers=min(8, len(sources) or 1)) as pool:
            list(pool.map(rewrite, sources))

        new_cases = []
        for case in cases:
            c = copy.deepcopy(case)
            if case.get("family") == "text" and case.get("should_pass"):
                source = str(case.get("input", {}).get("source_text") or "")
                if source:
                    c["input"]["candidate"] = rewrite(source)
                    c["llm_generated"] = True
                    c["input"]["pairwise_ref_text"] = generated.get(
                        case.get("section") or "", source)
            new_cases.append(c)
        return new_art, new_cases

    writer.model = model
    writer.temperature = temperature
    writer.base = base
    return writer
