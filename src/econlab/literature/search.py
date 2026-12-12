r"""文献检索：按主题从 OpenAlex/Crossref 拉取候选文献，产出标准 BibEntry。

与 verify.py 共用 ``HttpClient`` 协议与 ``BibEntry`` 数据结构，因此检索结果
可以直接送进核验器：

    entries = search_topics(["产学研合作 创新质量", "absorptive capacity"])
    report = verify_bibliography(entries)

设计原则
--------
1. 不自动改写论文正文：生成的 bibitem 供人工审阅后替换 REFERENCES 常量，
   避免固定 cite key 被破坏（正文里写死了 \cite{cohen1990} 等）。
2. 检索关键词可以来自 study/design JSON（自动抽取），也可以 manual 传入。
3. 中文期刊 OpenAlex 覆盖差，这是客观限制；检索器会标注 source 与每条的
   命中来源，中文主题建议配合资料库/CNKI 人工补充。
4. 失败降级 + 缓存，与核验器一致。
"""

from __future__ import annotations

import html
import json
import re
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .verify import OPENALEX_SEARCH, CROSSREF_SEARCH, USER_AGENT, BibEntry, HttpClient, UrllibClient
from .terms import translate_topic

REQUEST_INTERVAL = 0.12

# 每个主题最多取多少候选；过多会稀释后续人工筛选。
DEFAULT_PER_TOPIC = 5
CACHE_VERSION = 3  # 过滤规则变化时递增，旧缓存自动失效


@dataclass
class SearchHit:
    """一条检索命中：BibEntry + 检索元数据。"""

    entry: BibEntry
    topic: str = ""
    similarity: float = 0.0   # 检索词与标题的相关度（OpenAlex relevance_score 或标题相似度）
    source: str = ""          # OpenAlex / Crossref
    doi: str = ""
    abstract: str = ""
    cited_by: int = 0
    generated_key: str = ""   # 建议的 bibitem key
    work_type: str = ""       # OpenAlex type：article/book-chapter/dataset 等，用于过滤

    def to_dict(self) -> dict[str, Any]:
        d = {
            "topic": self.topic,
            "similarity": round(self.similarity, 3),
            "source": self.source,
            "doi": self.doi,
            "cited_by": self.cited_by,
            "generated_key": self.generated_key,
            "work_type": self.work_type,
            "abstract": self.abstract[:300],
        }
        d.update(
            {
                "key": self.entry.key,
                "title": self.entry.title,
                "year": self.entry.year,
                "authors": self.entry.authors,
                "journal": self.entry.journal,
                "volume": self.entry.volume,
                "issue": self.entry.issue,
                "pages": self.entry.pages,
            }
        )
        return d


def _valid_year(year: str) -> bool:
    """判断年份是否可用于规范引用。OpenAlex 缺年份时 str(None)="None"。"""
    y = (year or "").strip().lower()
    return bool(y) and y not in {"none", "nd", "null", "n/a"} and y.isdigit()


def _latin_or_cjk_key(authors: list[str], year: str, title: str) -> str:
    """生成 bibitem key：第一作者姓(拉丁转小写/中文保留) + 年份 + 标题首词。"""
    first = authors[0] if authors else (title.split()[0] if title else "ref")
    surname = re.split(r"[,，]", first)[0].strip()
    if re.search(r"[\u4e00-\u9fff]", surname):
        # 中文姓名：去空格后整体作为姓（王靖宇）。
        surname = re.sub(r"\s+", "", re.sub(r"[^\w\u4e00-\u9fff]", "", surname))
    else:
        # 拉丁姓名：OpenAlex 给的是 "Wesley Cohen"，取最后一个词作姓；
        # Crossref 给的是 "Cohen, W."，逗号切分后第一个词即姓。
        parts = [p for p in surname.split() if p]
        surname = re.sub(r"[^\w]", "", parts[-1].lower()) if parts else "ref"
    y = re.sub(r"\D", "", year) or "nd"
    word = ""
    for w in re.split(r"\W+", title):
        if w.isascii() and len(w) >= 4:
            word = w.lower()
            break
    return "_".join(p for p in [surname, y, word] if p)


def _clean(s: str) -> str:
    # OpenAlex 期刊名带 HTML 实体（如 "Journal of Business &amp; Economics"），
    # 不解码会原样进 LaTeX 并显示成 "&amp;"。
    s = html.unescape(s or "")
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s)).strip()


def _hit_from_dict(d: dict[str, Any]) -> SearchHit:
    """从 to_dict() 产物还原 SearchHit（缓存读回时用）。"""
    entry = BibEntry(
        key=d.get("key", ""),
        authors=d.get("authors", []),
        year=d.get("year", ""),
        title=d.get("title", ""),
        journal=d.get("journal", ""),
        volume=d.get("volume", ""),
        issue=d.get("issue", ""),
        pages=d.get("pages", ""),
    )
    return SearchHit(
        entry=entry,
        topic=d.get("topic", ""),
        similarity=d.get("similarity", 0.0),
        source=d.get("source", ""),
        doi=d.get("doi", ""),
        abstract=d.get("abstract", ""),
        cited_by=d.get("cited_by", 0),
        generated_key=d.get("generated_key", ""),
        work_type=d.get("work_type", ""),
    )


def _hit_from_openalex(work: dict[str, Any], topic: str) -> SearchHit:
    authors = [
        a.get("author", {}).get("display_name", "")
        for a in (work.get("authorships") or [])
    ]
    source = ""
    for loc in (work.get("locations") or []):
        src = (loc or {}).get("source") or {}
        if src.get("display_name"):
            source = src["display_name"]
            break
    if not source:
        source = ((work.get("primary_location") or {}).get("source") or {}).get("display_name", "")
    biblio = work.get("biblio") or {}
    abstract = _clean(work.get("abstract_inverted_index") and _invert_abstract(work["abstract_inverted_index"]) or "")
    entry = BibEntry(
        key="",
        authors=[a for a in authors if a],
        year=str(work.get("publication_year") or ""),
        title=_clean(work.get("display_name") or ""),
        journal=_clean(source),
        volume=biblio.get("volume") or "",
        issue=biblio.get("issue") or "",
        pages="–".join(p for p in [biblio.get("first_page"), biblio.get("last_page")] if p),
    )
    key = _latin_or_cjk_key(entry.authors, entry.year, entry.title)
    entry.key = key
    hit = SearchHit(
        entry=entry,
        topic=topic,
        similarity=float(work.get("relevance_score") or 0.0),
        source="OpenAlex",
        doi=work.get("doi", ""),
        abstract=abstract,
        cited_by=int(work.get("cited_by_count") or 0),
        generated_key=key,
    )
    hit.work_type = work.get("type", "")
    return hit


def _invert_abstract(inv: dict[str, list[int]]) -> str:
    """OpenAlex 倒排索引 → 文本。"""
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


def _hit_from_crossref(item: dict[str, Any], topic: str) -> SearchHit:
    authors = [
        " ".join(p for p in [a.get("given", ""), a.get("family", "")] if p).strip()
        for a in (item.get("author") or [])
    ]
    issued = (item.get("issued") or {}).get("date-parts") or [[]]
    year = str(issued[0][0]) if issued and issued[0] else ""
    entry = BibEntry(
        key="",
        authors=[a for a in authors if a],
        year=year,
        title=_clean((item.get("title") or [""])[0]),
        journal=_clean((item.get("container-title") or [""])[0]),
        volume=item.get("volume", ""),
        issue=item.get("issue", ""),
        pages=item.get("page", "").replace("--", "–"),
    )
    key = _latin_or_cjk_key(entry.authors, entry.year, entry.title)
    entry.key = key
    return SearchHit(
        entry=entry,
        topic=topic,
        source="Crossref",
        doi=item.get("DOI", ""),
        generated_key=key,
    )


def _search_one_topic(
    topic: str,
    limit: int,
    client: HttpClient,
    use_crossref: bool,
) -> list[SearchHit]:
    """对单个主题检索，返回候选列表；任何异常都降级为下一数据源。"""
    hits: list[SearchHit] = []

    # OpenAlex：中文主题召回差，但仍是主数据源（覆盖广、免费、无 key）。
    try:
        params = urllib.parse.urlencode(
            {
                "search": topic,
                "per-page": limit,
                "select": "id,display_name,publication_year,authorships,locations,primary_location,biblio,doi,abstract_inverted_index,cited_by_count",
                "mailto": "econlab@example.com",
            }
        )
        data = client.get_json(f"{OPENALEX_SEARCH}?{params}", {"User-Agent": USER_AGENT}, 15.0)
        for w in (data.get("results") or []):
            hit = _hit_from_openalex(w, topic)
            # 只排除明确的非学术文献类型。不能靠"期刊名为空"判断——那会
            # 误删正常期刊论文（OpenAlex 的 locations 字段经常为空但 type=article）。
            if hit.work_type in {"dataset", "preprint", "peer-review", "editorial", "erratum", "retraction"}:
                continue
            # 无年份的条目（None/nd）无法形成规范引用，直接排除。
            if not _valid_year(hit.entry.year):
                continue
            hits.append(hit)
    except Exception:
        pass  # 交由 Crossref 降级

    # OpenAlex 命中数不足时用 Crossref 补足（英文效果较好）。
    if len(hits) < limit and use_crossref:
        try:
            params = urllib.parse.urlencode(
                {
                    "query.bibliographic": topic,
                    "rows": limit - len(hits),
                    "select": "DOI,title,author,issued,container-title,volume,issue,page",
                }
            )
            data = client.get_json(f"{CROSSREF_SEARCH}?{params}", {"User-Agent": USER_AGENT}, 15.0)
            for it in (data.get("message", {}).get("items") or []):
                hit = _hit_from_crossref(it, topic)
                if not _valid_year(hit.entry.year):
                    continue
                hits.append(hit)
        except Exception:
            pass

    return hits[:limit]


def _dedupe(hits: list[SearchHit]) -> list[SearchHit]:
    """按 DOI 或 (标题前缀+年份) 去重，保留来源优先级与被引更高者。"""
    seen: dict[str, SearchHit] = {}
    out: list[SearchHit] = []
    for h in hits:
        norm_title = re.sub(r"\W+", "", h.entry.title.lower())[:60]
        ident = h.doi.lower() if h.doi else f"{norm_title}|{h.entry.year}"
        if ident in seen:
            prev = seen[ident]
            if h.cited_by > prev.cited_by:
                idx = out.index(prev)
                out[idx] = h
                seen[ident] = h
            continue
        seen[ident] = h
        out.append(h)
    return out


def topics_from_run(run_dir: str | Path) -> list[str]:
    """从 study.json / design.json 自动抽取检索主题，供 CLI 默认使用。

    抽取规则：study.title + study.keywords + design.key/outcome/mediators。
    中文主题在 OpenAlex 召回有限，CLI 会提示可手动传入英文主题。
    """
    run = Path(run_dir)
    topics: list[str] = []
    study_path, design_path = run / "study.json", run / "design.json"
    study: dict[str, Any] = {}
    design: dict[str, Any] = {}
    if study_path.exists():
        try:
            study = json.loads(study_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    if design_path.exists():
        try:
            design = json.loads(design_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    keywords = study.get("keywords", "")
    if keywords:
        topics.extend([k.strip() for k in re.split(r"[；;，,]", str(keywords)) if k.strip()])
    key = design.get("key") or []
    outcome = design.get("outcome", "")
    key_terms = [str(x) for x in key if x]
    if key_terms and outcome:
        topics.append(" ".join(key_terms) + " " + str(outcome))
    for med in design.get("mediators") or []:
        if med:
            topics.append(f"{' '.join(key_terms)} {med}".strip())

    seen: set[str] = set()
    return [t for t in topics if t and not (t in seen or seen.add(t))][:8]


def search_topics(
    topics: list[str],
    *,
    client: HttpClient | None = None,
    cache_path: str | Path | None = None,
    use_crossref: bool = True,
    per_topic: int = DEFAULT_PER_TOPIC,
    interval: float = REQUEST_INTERVAL,
    translate: bool = True,
) -> list[SearchHit]:
    """对多个主题检索候选并去重。缓存命中则跳过网络。

    translate=True 时把中文主题按学术术语表英译后再检索——OpenAlex 的
    中文期刊覆盖弱，但英文关键词能召回同一研究主题的英文文献。
    """
    client = client or UrllibClient()
    if translate:
        topics = [translate_topic(t) for t in topics]
        topics = [t for t in topics if t]
    cache: dict[str, Any] = {}
    if cache_path and Path(cache_path).exists():
        try:
            raw = json.loads(Path(cache_path).read_text(encoding="utf-8"))
            # 版本校验：过滤规则/字段变化后旧缓存自动失效，避免把历史脏数据读回来。
            if isinstance(raw, dict) and raw.get("_version") == CACHE_VERSION:
                cache = raw.get("topics", {})
        except (json.JSONDecodeError, OSError):
            cache = {}

    hits: list[SearchHit] = []
    for i, topic in enumerate(topics):
        cached = cache.get(topic)
        if cached:
            hits.extend(_hit_from_dict(h) for h in cached)
        else:
            hits.extend(_search_one_topic(topic, per_topic, client, use_crossref))
        if i < len(topics) - 1:
            time.sleep(interval)

    # 按 key 去重（同一文献可能被多个主题命中）。
    seen: set[str] = set()
    unique: list[SearchHit] = []
    for h in _dedupe(hits):
        k = h.entry.key
        if k in seen:
            continue
        seen.add(k)
        unique.append(h)

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(
            json.dumps(
                {
                    "_version": CACHE_VERSION,
                    "topics": {t: [h.to_dict() for h in hits if h.topic == t] for t in topics},
                },
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )
    return _dedupe(unique)


def hits_to_bibliography(hits: list[SearchHit]) -> str:
    """把检索命中转成可直接粘贴的 LaTeX bibliography 片段。"""
    lines = [r"\begin{thebibliography}{99}", r"\footnotesize", ""]
    for h in hits:
        e = h.entry
        author_str = ", ".join(e.authors) if e.authors else "Unknown"
        lines.append(f"\\bibitem{{{e.key}}} {author_str} ({e.year}).")
        lines.append(f"{e.title}.")
        if e.journal:
            tail = f"\\emph{{{e.journal}}}"
            if e.volume:
                tail += f", {e.volume}"
                if e.issue:
                    tail += f"({e.issue})"
            if e.pages:
                tail += f", {e.pages}"
            lines.append(tail + ".")
        lines.append("")
    lines.append(r"\end{thebibliography}")
    return "\n".join(lines) + "\n"
