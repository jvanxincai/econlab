"""文献核验器：把 LaTeX bibliography 里的条目逐条与外部数据库核对。

设计原则
--------
1. 只做代码能可靠判断的事：标题相似度、年份、作者姓氏、期刊名、卷期页。
   不判断「正文观点是否真的出自该文献」——那需要读原文，属于人工复核。
2. 失败降级：网络错误、限流（429）、解析失败都不抛给调用方，记为 ``unverified``
   并附上原因，保证核验器永远不会让论文生成链中断。
3. 带缓存：同一条目在网络失败时可回退到本地缓存，避免重复请求与限流。
4. 零新增硬依赖：用标准库 ``urllib`` 发请求；HTTP 客户端可注入以便测试 mock。

用法
----
    from econlab.literature import parse_bibliography, verify_bibliography
    entries = parse_bibliography(latex_text)
    report = verify_bibliography(entries)          # 默认 OpenAlex
    print(report["summary"])
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Protocol

# ---------------------------------------------------------------------------
# 常量
# ---------------------------------------------------------------------------

OPENALEX_SEARCH = "https://api.openalex.org/works"
CROSSREF_SEARCH = "https://api.crossref.org/works"
USER_AGENT = "EconLab-Literature-Verifier/1.0 (mailto:econlab@example.com)"

# 标题相似度阈值：低于此值视为「未找到匹配条目」。
# 0.72 允许 DOI 版本/缩写差异，同时仍能排除「同作者不同文章」的误配。
TITLE_MATCH_THRESHOLD = 0.72
REQUEST_INTERVAL = 0.12  # 秒； polite pool 轻量限速


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


@dataclass
class BibEntry:
    """从 bibliography 解析出的一条文献。"""

    key: str
    authors: list[str] = field(default_factory=list)
    year: str = ""
    title: str = ""
    journal: str = ""
    volume: str = ""
    issue: str = ""
    pages: str = ""
    raw: str = ""

    @property
    def first_author_surname(self) -> str:
        if not self.authors:
            return ""
        return re.split(r"[,，]", self.authors[0])[0].strip()

    @property
    def search_query(self) -> str:
        """构造检索串：只用标题。

        OpenAlex 的 ``search`` 是全文相关性检索（不是字段精确匹配），
        拼接作者名/年份会引入噪声词，反而把真正文献挤出前 5 条。
        实测裸标题检索相似度 ~1.0，拼接后降到 ~0.6，故这里只传标题。
        """
        return self.title


@dataclass
class VerifyReport:
    """核验报告。"""

    total: int
    results: list[dict[str, Any]]
    summary: dict[str, int]
    generated_at: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HttpClient(Protocol):
    """可注入的 HTTP 客户端协议，便于测试时 mock。"""

    def get_json(self, url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]: ...


class UrllibClient:
    """标准库实现，无新增依赖。"""

    def get_json(self, url: str, headers: dict[str, str], timeout: float) -> dict[str, Any]:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------

_BIBITEM_RE = re.compile(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem\{|\\end\{thebibliography\})", re.S)
_YEAR_RE = re.compile(r"\((\d{4}[a-z]?)\)")
_EMPH_RE = re.compile(r"\\emph\{([^}]*)\}")


def _clean(s: str) -> str:
    """去掉 LaTeX 标记与多余空白，保留可读文本。"""
    s = s.replace(r"\%", "%").replace("---", "–").replace("--", "–")
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = s.replace("{", " ").replace("}", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_bibliography(latex: str) -> list[BibEntry]:
    """从 LaTeX 文本中解析出 ``thebibliography`` 内的所有条目。

    容错：缺字段的条目标空串，不抛异常。只解析能识别到年份的条目，
    因为年份是后续匹配的关键锚点；无年份条目保留但标记 title 全文。
    """
    entries: list[BibEntry] = []
    for m in _BIBITEM_RE.finditer(latex):
        key, body = m.group(1), m.group(2)
        raw = _clean(body)
        year_m = _YEAR_RE.search(body)
        year = year_m.group(1) if year_m else ""

        # 作者段：年份之前的文本，按逗号/and/中文顿号切分。
        head = body[: year_m.start()] if year_m else body[:200]
        head = _clean(head).rstrip(".,; ")
        authors = [a.strip() for a in re.split(r",\s*(?=[A-Z\u4e00-\u9fff])|\s+and\s+|、", head) if a.strip()]

        # 年份之后的文本为「标题. 期刊, 卷(期), 页码.」
        tail = body[year_m.end() :] if year_m else body
        tail_clean = _clean(tail)

        emph = _EMPH_RE.search(tail)
        journal = _clean(emph.group(1)) if emph else ""

        # 标题：年份后到第一个句点（期刊名前）或 \emph 之前。
        # 年份后常紧跟一个句点（如 "(2023).\nWhen should..."），必须先剥掉，
        # 否则 split(".")[0] 得到空串。
        title_src = tail[: emph.start()] if emph else tail
        title = _clean(title_src).lstrip(".").strip().split(".")[0].strip()

        # 卷(期) 与页码：从 \emph 之后的文本里抓。
        after = _clean(tail[emph.end() :]) if emph else ""
        vol_m = re.search(r"(\d+)\s*\(\s*(\d+)\s*\)", after)
        volume = vol_m.group(1) if vol_m else ""
        issue = vol_m.group(2) if vol_m else ""
        pg_m = re.search(r"(\d+)\s*(?:--|–|-)\s*(\d+)", after)
        pages = f"{pg_m.group(1)}–{pg_m.group(2)}" if pg_m else ""

        # 书籍类条目：\emph{...} 是书名而非期刊名，且 \emph 后没有卷期页码。
        # 此时把书名提升为标题，否则检索串只剩作者+年份，召回会很差。
        if not title and journal and not vol_m and not pg_m:
            title, journal = journal, ""

        entries.append(
            BibEntry(
                key=key,
                authors=authors,
                year=year,
                title=title,
                journal=journal,
                volume=volume,
                issue=issue,
                pages=pages,
                raw=raw[:300],
            )
        )
    return entries


# ---------------------------------------------------------------------------
# 数据库查询
# ---------------------------------------------------------------------------


def _normalize_title(s: str) -> str:
    """归一标题用于相似度比较：小写、去 LaTeX、去标点。"""
    s = _clean(s).lower()
    return re.sub(r"[^\w\u4e00-\u9fff\s]", " ", s).strip()


def _title_similarity(a: str, b: str) -> float:
    na, nb = _normalize_title(a), _normalize_title(b)
    if not na or not nb:
        return 0.0
    return SequenceMatcher(None, na, nb).ratio()


def _openalex_to_candidate(work: dict[str, Any]) -> dict[str, Any]:
    """把 OpenAlex work 归一成统一候选结构。"""
    authors = [
        a.get("author", {}).get("display_name", "")
        for a in (work.get("authorships") or [])[:5]
    ]
    loc = (work.get("locations") or [])
    source = ""
    for l in loc:
        src = (l or {}).get("source") or {}
        if src.get("display_name"):
            source = src["display_name"]
            break
    if not source:
        primary = (work.get("primary_location") or {}).get("source") or {}
        source = primary.get("display_name", "")
    biblio = work.get("biblio") or {}
    return {
        "title": work.get("display_name") or work.get("title") or "",
        "year": str(work.get("publication_year") or ""),
        "authors": [a for a in authors if a],
        "journal": source,
        "volume": biblio.get("volume") or "",
        "issue": biblio.get("issue") or "",
        "pages": "–".join(p for p in [biblio.get("first_page"), biblio.get("last_page")] if p),
        "doi": work.get("doi", ""),
        "source": "OpenAlex",
    }


def _crossref_to_candidate(item: dict[str, Any]) -> dict[str, Any]:
    """把 Crossref work 归一成统一候选结构。"""
    title = (item.get("title") or [""])[0]
    authors = [
        " ".join(p for p in [a.get("given", ""), a.get("family", "")] if p).strip()
        for a in (item.get("author") or [])[:5]
    ]
    issued = (item.get("issued") or {}).get("date-parts") or [[]]
    year = str(issued[0][0]) if issued and issued[0] else ""
    return {
        "title": title,
        "year": year,
        "authors": [a for a in authors if a],
        "journal": (item.get("container-title") or [""])[0],
        "volume": item.get("volume", ""),
        "issue": item.get("issue", ""),
        "pages": item.get("page", "").replace("--", "–"),
        "doi": item.get("DOI", ""),
        "source": "Crossref",
    }


def _search_openalex(entry: BibEntry, client: HttpClient) -> dict[str, Any]:
    params = urllib.parse.urlencode(
        {"search": entry.search_query, "per-page": 5, "mailto": "econlab@example.com"}
    )
    data = client.get_json(f"{OPENALEX_SEARCH}?{params}", {"User-Agent": USER_AGENT}, 15.0)
    candidates = [_openalex_to_candidate(w) for w in (data.get("results") or [])]
    return _best_candidate(entry, candidates)


def _search_crossref(entry: BibEntry, client: HttpClient) -> dict[str, Any]:
    params = urllib.parse.urlencode(
        {"query.bibliographic": entry.search_query, "rows": 5, "select": "DOI,title,author,issued,container-title,volume,issue,page"}
    )
    data = client.get_json(f"{CROSSREF_SEARCH}?{params}", {"User-Agent": USER_AGENT}, 15.0)
    candidates = [_crossref_to_candidate(it) for it in (data.get("message", {}).get("items") or [])]
    return _best_candidate(entry, candidates)


def _best_candidate(entry: BibEntry, candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """按标题相似度选最佳候选，附带年份/作者/期刊一致性判定。"""
    if not candidates:
        return {"status": "not_found", "reason": "数据库无返回结果"}
    scored = [(_title_similarity(entry.title, c["title"]), c) for c in candidates]
    score, best = max(scored, key=lambda x: x[0])
    if score < TITLE_MATCH_THRESHOLD:
        return {
            "status": "not_found",
            "reason": f"最高标题相似度 {score:.2f} 低于阈值 {TITLE_MATCH_THRESHOLD}",
            "best_title": best["title"],
            "best_year": best.get("year", ""),
            "best_doi": best.get("doi", ""),
            "similarity": round(score, 3),
        }

    best["similarity"] = round(score, 3)
    year_ok = bool(entry.year) and entry.year.rstrip("a-z") == best.get("year", "").rstrip("a-z")
    surname = entry.first_author_surname.lower()
    author_ok = any(surname in a.lower() for a in best.get("authors", [])) if surname else False
    journal_ok = (
        _title_similarity(entry.journal, best.get("journal", "")) >= 0.6 if entry.journal else False
    )
    best["checks"] = {
        "year": "ok" if year_ok else "mismatch",
        "author": "ok" if author_ok else "mismatch",
        "journal": "ok" if journal_ok else "mismatch",
        "volume": "ok" if entry.volume and str(entry.volume) == str(best.get("volume", "")) else ("mismatch" if entry.volume else "n/a"),
        "pages": "ok" if entry.pages and entry.pages.replace("–", "") in str(best.get("pages", "")).replace("–", "") else ("mismatch" if entry.pages else "n/a"),
    }
    # 标题高度吻合（>=0.9）时，同一文献的不同版本/年份差异不作为误配：
    # OpenAlex 常把 working paper 版与期刊版记为多条，年份不同属正常。
    if score >= 0.9 and author_ok:
        best["status"] = "verified"
        best["reason"] = ""
    elif not year_ok and not author_ok:
        best["status"] = "suspect"
        best["reason"] = "标题相近但年份与第一作者均不匹配，疑似误配"
    else:
        best["status"] = "verified"
        best["reason"] = ""
    return best


# ---------------------------------------------------------------------------
# 核验主流程
# ---------------------------------------------------------------------------

def _load_cache(cache_path: str | Path | None) -> dict[str, Any]:
    if not cache_path or not Path(cache_path).exists():
        return {}
    try:
        return json.loads(Path(cache_path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def verify_bibliography(
    entries: list[BibEntry],
    *,
    client: HttpClient | None = None,
    cache_path: str | Path | None = None,
    use_crossref: bool = True,
    interval: float = REQUEST_INTERVAL,
    now_fn: Callable[[], str] | None = None,
) -> VerifyReport:
    """逐条核验 bibliography，返回结构化报告。

    任何单条的网络/解析异常都被捕获并记为 ``unverified``；不影响其他条目。
    """
    client = client or UrllibClient()
    cache = _load_cache(cache_path)
    results: list[dict[str, Any]] = []
    notes: list[str] = []

    for i, entry in enumerate(entries):
        result: dict[str, Any] = {
            "key": entry.key,
            "title": entry.title,
            "year": entry.year,
            "authors": entry.authors,
            "journal": entry.journal,
            "volume": entry.volume,
            "issue": entry.issue,
            "pages": entry.pages,
        }

        cached = cache.get(entry.key)
        if cached and cached.get("status") in ("verified", "suspect", "not_found"):
            result.update(cached)
            result["from_cache"] = True
            results.append(result)
            continue

        candidate: dict[str, Any] | None = None
        errors: list[str] = []          # 仅网络/解析异常
        no_match_reasons: list[str] = []  # 数据库明确返回「无匹配」
        for search in ([_search_openalex] + ([_search_crossref] if use_crossref else [])):
            try:
                cand = search(entry, client)
                if cand.get("status") == "not_found":
                    no_match_reasons.append(cand.get("reason", "no match"))
                    continue
                candidate = cand
                break
            except Exception as exc:  # 429 / timeout / JSON 错误等全部降级
                errors.append(f"{search.__name__}: {type(exc).__name__}: {str(exc)[:80]}")

        if candidate:
            result.update(candidate)
            result["from_cache"] = False
        else:
            # 全部来源「明确没找到」→ not_found；有异常且无候选 → unverified。
            # 两者必须分开，否则「确实没有此文献」会被误报成「核验失败」。
            if errors:
                status = "unverified"
                reason = "; ".join(errors + no_match_reasons)
            elif no_match_reasons:
                status = "not_found"
                reason = "; ".join(no_match_reasons)
            else:
                status = "unverified"
                reason = "未执行查询"
            result.update({"status": status, "reason": reason, "from_cache": False})
            if errors:
                notes.append(f"{entry.key}: {result['reason']}")

        results.append(result)
        if i < len(entries) - 1:
            time.sleep(interval)

    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    summary = {
        "total": len(results),
        "verified": counts.get("verified", 0),
        "suspect": counts.get("suspect", 0),
        "not_found": counts.get("not_found", 0),
        "unverified": counts.get("unverified", 0),
    }

    gen = now_fn or (lambda: time.strftime("%Y-%m-%d %H:%M:%S"))
    return VerifyReport(total=len(results), results=results, summary=summary, generated_at=gen(), notes=notes)


def write_report(report: VerifyReport, path: str | Path) -> Path:
    """把核验报告写成 JSON；目录不存在时自动创建。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p
