r"""正文观点与文献的一致性核验：判断引用句的观点是否真出自该文献。

与 verify.py 的区别
-------------------
verify.py 只核验「条目存在、元数据对得上」，无法判断观点归属。
本模块回答更难的问题：正文里 ``\cite{key}`` 那句话，文献真的支持吗？

实现路径
--------
1. 从正文抽取每个 ``\cite{key}`` 所在的完整句子（含上下文）。
2. 从 OpenAlex 取该文献摘要（abstract_inverted_index → 文本）。
3. 把「引用句 + 摘要」交给 LLM 做三分类：supported / partial / unsupported，
   并要求给出简短理由。

诚实边界（必须遵守）
--------------------
- 摘要是文献的浓缩，**摘要不支持 ≠ 文献不支持**。判定为 unsupported 只表示
  「需人工复核」，不是「文献造假」的结论。报告里必须写明这一点。
- 无摘要、无 LLM 密钥、调用失败时一律记 ``undetermined``，绝不默认通过。
- LLM 判定属于概率性意见，不是确定性门禁；本模块输出供人工审阅，不改论文生成链。

用法
----
    from econlab.literature import verify_attribution
    report = verify_attribution(main_tex, entries)
"""

from __future__ import annotations

import html
import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .verify import OPENALEX_SEARCH, USER_AGENT, BibEntry, HttpClient, UrllibClient

# 判定标签
SUPPORTED = "supported"
PARTIAL = "partial"
UNSUPPORTED = "unsupported"
UNDETERMINED = "undetermined"


@dataclass
class CitationClaim:
    """一条正文引用及其待核观点。"""

    key: str
    sentence: str
    section: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AttributionReport:
    """观点归属核验报告。"""

    total: int
    results: list[dict[str, Any]]
    summary: dict[str, int]
    generated_at: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# 正文引用句抽取
# ---------------------------------------------------------------------------

_SENT_SPLIT = re.compile(r"(?<=[。！？；!?;])|\n{2,}")
_CITE_RE = re.compile(r"\\cite\{([^}]+)\}")
_SECTION_RE = re.compile(r"\\(?:sub)?section\{([^}]+)\}")


def _strip_tex(s: str) -> str:
    """去掉 LaTeX 命令，留下可读中文正文（保留百分号转义处理）。"""
    s = s.replace(r"\%", "%")
    s = re.sub(r"\\(?:label|ref|eqref|cite|input|includegraphics)\{[^}]*\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?", " ", s)
    s = s.replace("{", " ").replace("}", " ").replace("$", " ")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def extract_citation_claims(tex: str) -> list[CitationClaim]:
    r"""从正文（不含 bibliography）抽取每个 cite 所在的句子。

    多 key 的 ``\cite{a,b}`` 会拆成两条 claim，共用同一句观点。
    同一句里的每个 cite 都单独核验，避免张冠李戴。
    """
    body = tex.split(r"\begin{thebibliography}")[0]
    claims: list[CitationClaim] = []
    current_section = ""
    # 按段落/句子切，但保留 cite 命令本身以便定位
    chunks = _SENT_SPLIT.split(body)
    for chunk in chunks:
        sec_m = _SECTION_RE.search(chunk)
        if sec_m:
            current_section = sec_m.group(1)
        for cite_m in _CITE_RE.finditer(chunk):
            keys = [k.strip() for k in cite_m.group(1).split(",") if k.strip()]
            # 取 cite 前后整块作为观点句（chunk 已是句/段级）
            sentence = _strip_tex(chunk)
            if not sentence or len(sentence) < 4:
                continue
            for k in keys:
                claims.append(CitationClaim(key=k, sentence=sentence, section=current_section))
    return claims


# ---------------------------------------------------------------------------
# 摘要获取
# ---------------------------------------------------------------------------

def _invert_abstract(inv: dict[str, list[int]]) -> str:
    positions: list[tuple[int, str]] = []
    for word, idxs in (inv or {}).items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


def fetch_abstract(entry: BibEntry, client: HttpClient) -> tuple[str, str]:
    """按标题取摘要，返回 ``(摘要, 状态)``。

    状态：ok / no_abstract / no_match / rate_limited / error。
    区分「确实没有摘要」与「被限流取不到」很重要：后者应提示重试，
    而不是让用户误以为文献没有摘要。
    """
    try:
        params = urllib.parse.urlencode(
            {"search": entry.title, "per-page": 3, "mailto": "econlab@example.com"}
        )
        data = client.get_json(f"{OPENALEX_SEARCH}?{params}", {"User-Agent": USER_AGENT}, 15.0)
        from .verify import _title_similarity

        target = entry.title or ""
        best_score, best_abstract = 0.0, ""
        for w in (data.get("results") or []):
            title = w.get("display_name") or ""
            sim = _title_similarity(target, title)
            if sim > best_score:
                best_score = sim
                inv = w.get("abstract_inverted_index") or {}
                best_abstract = html.unescape(_invert_abstract(inv))
        # 只有标题足够接近才用其摘要，避免张冠李戴
        if best_score < 0.72:
            return "", "no_match"
        if not best_abstract:
            return "", "no_abstract"
        return best_abstract, "ok"
    except Exception as exc:
        msg = str(exc).lower()
        if "429" in msg or "too many" in msg or "rate" in msg:
            return "", "rate_limited"
        return "", f"error:{type(exc).__name__}"


# ---------------------------------------------------------------------------
# LLM 判定
# ---------------------------------------------------------------------------

JUDGE_PROMPT = r"""你是严谨的学术论文审稿助手。请判断「正文引用句」的观点是否能由「文献摘要」支持。

正文引用句（在论文中用 \cite 引用了这篇文献）：
{claim}

文献标题：{title}
文献摘要：
{abstract}

请严格按以下 JSON 格式输出，不要输出其它文字：
{{"verdict": "supported|partial|unsupported", "reason": "一句话理由，指出摘要中支持或矛盾的具体表述"}}

判定标准：
- supported：摘要明确表达了正文引用句的核心观点。
- partial：摘要只涉及部分观点，或相关性较弱但有联系。
- unsupported：摘要与正文观点无关，或表达了相反结论。

注意：摘要只是文献浓缩，摘要未提及不等于文献一定不支持。若摘要信息不足以下结论，请判 partial 并说明理由。"""

LLMClient = Callable[[str], str]
"""LLM 客户端协议：输入 prompt，输出文本（JSON 字符串）。"""


def _make_llm_client() -> LLMClient | None:
    """从环境变量/本地配置构造 LLM 客户端；无密钥返回 None。"""
    from ..local_config import load_local_env
    load_local_env()
    key = os.environ.get("EVAL_LLM_API_KEY") or os.environ.get("LLM_API_KEY") or ""
    if not key:
        return None
    base = os.environ.get("EVAL_LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.environ.get("EVAL_GEN_MODEL") or os.environ.get("EVAL_LLM_MODEL", "deepseek-flash")

    def call(prompt: str) -> str:
        import urllib.request

        body: dict = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 300,
            "messages": [{"role": "user", "content": prompt}],
        }
        # DeepSeek 推理模型（flash/pro）默认把 max_tokens 耗尽在 reasoning 上，
        # 300 token 的小核验请求会拿不到正文；关闭 thinking 稳定且更省。
        if "api.deepseek.com" in base:
            body["thinking"] = {"type": "disabled"}
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"]

    return call


def _parse_verdict(text: str) -> tuple[str, str]:
    """从 LLM 输出里解析 JSON；失败返回 undetermined，绝不猜。"""
    if not text:
        return UNDETERMINED, "LLM 返回空"
    # 容错：提取第一个 {...} 块
    m = re.search(r"\{[^{}]*\}", text, re.S)
    if not m:
        return UNDETERMINED, "LLM 输出无 JSON"
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return UNDETERMINED, "LLM JSON 解析失败"
    verdict = str(d.get("verdict", "")).strip().lower()
    if verdict not in {SUPPORTED, PARTIAL, UNSUPPORTED}:
        return UNDETERMINED, f"未知判定值：{verdict}"
    reason = str(d.get("reason", ""))[:200]
    return verdict, reason


_STATUS_REASON = {
    "no_abstract": "OpenAlex 该条目无摘要，无法判定；需查原文",
    "no_match": "OpenAlex 未找到标题匹配的条目，无法判定；需查原文",
    "rate_limited": "OpenAlex 限流（429），摘要未取到；请稍后重试",
}


def judge_claim(
    claim: str,
    title: str,
    abstract: str,
    llm: LLMClient | None,
    abstract_status: str = "ok",
) -> dict[str, str]:
    """判断一条引用句是否被摘要支持。无摘要/无 LLM 时保守降级。"""
    if not abstract:
        reason = _STATUS_REASON.get(abstract_status, "摘要不可用，无法判定")
        if abstract_status.startswith("error:"):
            reason = f"摘要获取失败（{abstract_status}），无法判定"
        return {"verdict": UNDETERMINED, "reason": reason}
    if not llm:
        return {"verdict": UNDETERMINED, "reason": "未配置 LLM 密钥，无法语义判定；需人工复核"}
    prompt = JUDGE_PROMPT.format(claim=claim[:600], title=title[:200], abstract=abstract[:2500])
    try:
        verdict, reason = _parse_verdict(llm(prompt))
    except Exception as exc:
        verdict, reason = UNDETERMINED, f"LLM 调用失败：{type(exc).__name__}: {str(exc)[:60]}"
    return {"verdict": verdict, "reason": reason}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def verify_attribution(
    tex: str,
    entries: list[BibEntry],
    *,
    client: HttpClient | None = None,
    llm: LLMClient | None = None,
    auto_llm: bool = True,
    cache_path: str | Path | None = None,
    interval: float = 0.5,
) -> AttributionReport:
    """核验正文中每个 cite 的观点是否由文献摘要支持。

    参数
    ----
    tex : 论文 main.tex 全文
    entries : 已解析的 bibliography 条目（用于取标题）
    client : HTTP 客户端（可 mock）
    llm : LLM 客户端（可 mock）；None 时按 auto_llm 尝试环境变量
    auto_llm : 是否自动从环境变量构造 LLM 客户端
    cache_path : 摘要缓存 JSON（避免重复请求）

    返回
    ----
    AttributionReport：每条 cite 的判定与理由，附汇总。
    """
    client = client or UrllibClient()
    if llm is None and auto_llm:
        llm = _make_llm_client()

    by_key = {e.key: e for e in entries}
    claims = extract_citation_claims(tex)
    cache: dict[str, Any] = {}
    if cache_path and Path(cache_path).exists():
        try:
            cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache = {}

    results: list[dict[str, Any]] = []
    for idx, claim in enumerate(claims):
        entry = by_key.get(claim.key)
        row: dict[str, Any] = claim.to_dict()
        if not entry:
            row.update({"verdict": UNDETERMINED, "reason": "正文引用的 key 不在 bibliography 中",
                        "title": "", "abstract": ""})
            results.append(row)
            continue

        cached = cache.get(claim.key, {})
        abstract = cached.get("abstract")
        status = cached.get("status", "ok")
        if abstract is None:
            abstract, status = fetch_abstract(entry, client)
            cache[claim.key] = {"abstract": abstract, "status": status}

        judged = judge_claim(claim.sentence, entry.title, abstract, llm, status)
        row.update({**judged, "title": entry.title, "abstract": abstract[:400],
                    "abstract_status": status})
        results.append(row)
        # 批量请求要限速，否则 OpenAlex 429 会让全部摘要都取不到。
        if idx < len(claims) - 1 and interval > 0:
            import time

            time.sleep(interval)

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    counts: dict[str, int] = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    summary = {
        "total": len(results),
        SUPPORTED: counts.get(SUPPORTED, 0),
        PARTIAL: counts.get(PARTIAL, 0),
        UNSUPPORTED: counts.get(UNSUPPORTED, 0),
        UNDETERMINED: counts.get(UNDETERMINED, 0),
    }
    import time
    return AttributionReport(
        total=len(results), results=results, summary=summary,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        notes=["摘要未支持不等于文献不支持；unsupported/undetermined 均需人工查原文确认。"],
    )


def write_attribution_report(report: AttributionReport, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p
