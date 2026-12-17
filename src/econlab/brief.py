"""文字研究简述 -> 研究设计（规则解析，零 LLM 依赖）。

用户上传数据后，可以用一段中文说明「谁是被解释变量、谁的解释变量、做哪些分析」。
本模块把这段话翻成 :class:`~econlab.design.Design` 能直接吃下的 dict，
并附一份**识别回执**：哪句话被认成了哪个字段、用的是哪一列、置信度如何。
认不出来的一律进 ``unresolved``，让前端提示用户手填——绝不拿一个"看起来像"的
列名顶上去。这是工作台"可审计、不编数"在输入侧的延伸。

设计要点：

* 纯标准库，不依赖 pandas / LLM，Web 进程可直接调用；
* 按逗号切成小句，每句先判角色再取值，避免「替换核心解释变量」被当成新解释变量；
* 列名解析四级匹配：精确 -> 包含 -> 别名 -> 模糊（difflib），每级都记在回执里；
* 多分类分组（如「东中西部」）靠列画像里的 ``values`` 判断，而不是猜。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any

_SPLIT_NAME = re.compile(r"[、,，;；/]|以及|并且|和|及|与")
_TRIM = re.compile(r"^(?:把|将|以|用|采用|选取|选|取|加入|包括|检验|做|在|对)+|(?:的)?(?:变量|指标|这一列|这个变量|列)$")
_CLAUSE = re.compile(r"[，,。！？\n；;]")

# 角色 -> 触发词。一个句子可能命中多个角色，按这里从上到下取第一个。
_ROLE_WORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("outcome", ("被解释变量", "因变量", "结果变量")),
    ("mediators", ("中介变量", "机制变量", "中介效应", "中介作用", "中介渠道", "传导机制", "作用机制", "机制作用", "的机制")),
    ("iv", ("工具变量", "iv估计", "IV估计")),
    ("cluster", ("聚类", "标准误聚")),
    ("fe", ("固定效应", "个体效应", "时间效应")),
    ("controls", ("控制变量", "控制其他", "还要控制", "控制")),
    ("key", ("核心解释变量", "关键解释变量", "核心自变量", "解释变量", "自变量", "核心解释")),
    ("weight", ("权重", "加权")),
)

# 在命中角色的句子里，这些词出现时该角色不生效（例如稳健性里的「替换核心解释变量」）
_NEGATE = {
    "key": ("替换", "替代", "更换", "稳健"),
    # 「对因变量做缩尾」「替换因变量」是在说稳健性检验，不是重新指定因变量
    "outcome": ("替换", "替代", "更换", "稳健", "缩尾", "滞后", "winso", "做"),
    "mediators": ("做中介", "检验中介"),
    # 「作为工具变量做2SLS」里的 iv 角色由稳健性段处理，避免把「做2SLS」当列名
    "iv": ("做2SLS", "做2sls", "做IV", "进行"),
}

# 稳健性关键词 -> (kind, 是否需要额外列)。顺序即写回 design 的顺序。
_ROBUST_WORDS: tuple[tuple[tuple[str, ...], str, bool], ...] = (
    (("替换核心解释变量", "替代核心解释变量", "更换核心解释变量", "替换解释变量"), "replace_key", True),
    (("替换因变量", "替代因变量", "替换被解释变量", "更换因变量"), "alt", True),
    (("缩尾", "winsor", "Winsor"), "winsor", False),
    (("滞后", "lag", "Lag"), "lag", False),
    (("工具变量", "2SLS", "2sls", "IV估计", "iv估计"), "iv", True),
    (("缩短样本", "缩短区间", "样本区间", "子区间", "限定年份", "截取年份"), "subsample_year", False),
    (("加权估计", "加权回归"), "weight", True),
    (("平方项", "二次项", "非线性"), "quadratic", False),
    (("分位数回归", "分位数"), "quantile", False),
    (("剔除", "只保留", "子样本"), "subsample", True),
)

_FE_ALIAS = {
    "个体": ("个体", "企业", "公司", "单位", "id", "ID"),
    "企业": ("企业", "公司", "firm", "id", "ID"),
    "公司": ("公司", "企业", "firm"),
    "时间": ("年份", "年度", "时间", "year", "date"),
    "年份": ("年份", "年度", "year"),
    "地区": ("地区", "省份", "城市", "区域", "region"),
    "行业": ("行业", "产业", "industry"),
    "产品": ("产品", "商品", "product"),
}

# 分组语义词 -> 找取值里含这些字样的列（用于「按东中西部划分」）
_GROUP_VALUES = {
    "东中西部": ("东", "中", "西"),
    "东部西部": ("东", "西"),
    "高低": ("高", "低"),
    "是否": ("是", "否"),
}

# 中文经济学概念 -> 常见英文列名/缩写线索。规则版在字面匹配失败后靠这层搭语义桥，
# 让「全要素生产率→tfp」「盈利能力→roa」在无 LLM（余额不足/离线）时也能认出。
# 每条是 (概念词, 可能出现的列名片段候选)，按出现顺序取第一个在数据里命中的。
# 只在概念词**完整出现**在口语片段里时才触发，避免误伤。
_CONCEPT_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("全要素生产率", ("tfp", "tfp_", "全要素")),
    ("全要素", ("tfp",)),
    ("产品质量", ("quality", "qual")),
    ("创新质量", ("quality", "innov", "patent")),
    ("盈利能力", ("roa", "roe", "profit", "margin")),
    ("资产收益率", ("roa", "roe")),
    ("资本深化", ("lncapint", "capint", "capital")),
    ("资本密集", ("lncapint", "capint")),
    ("企业规模", ("lnsize", "size", "asset")),
    ("企业年龄", ("lnage", "age", "firmage")),
    ("杠杆率", ("leverage", "lev", "debt")),
    ("资产负债率", ("leverage", "lev")),
    ("产权性质", ("soe", "ownership", "state")),
    ("国有", ("soe",)),
    ("上市", ("public", "list")),
    ("合作研发", ("collab", "coop", "rd", "collaboration")),
    ("合作广度", ("breadth", "scope", "coop")),
    ("赫芬达尔", ("hhi",)),
    ("行业集中", ("hhi",)),
)

# 列画像语义兜底：这些列通常扮演固定角色（无 LLM 时据此避免把 year 当解释变量）。
_ROLE_HINTS = {
    "time": ("year", "date", "时间", "年份", "年度"),
    "id": ("id", "code", "编号", "标识"),
}


@dataclass
class BriefResult:
    """解析结果：设计 + 回执 + 未识别项 + 提示。"""

    design: dict[str, Any]
    receipt: list[dict[str, str]] = field(default_factory=list)
    unresolved: list[dict[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # 本次文字里要求调动哪些组件（C1..C7）。空列表 = 没说，交给中枢按设计推断。
    components: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _Cols:
    """列名匹配的只读视图：精确 -> 包含 -> 别名 -> 模糊，每一步都留痕。"""

    def __init__(self, columns: list[dict[str, Any]], guess: dict[str, Any] | None) -> None:
        self.meta = {str(c.get("name", "")): c for c in columns if c.get("name")}
        self.names = list(self.meta)
        self.guess = guess or {}

    @staticmethod
    def _clean(raw: str) -> str:
        text = re.sub(r"\s+", "", str(raw or ""))
        text = _TRIM.sub("", text)
        text = text.strip("：:。、，,的")
        # 去掉「为/是」这类尾巴：「某个不存在的变量为核心解释变量」->「某个不存在的变量」
        return re.sub(r"(?:为|是)$", "", text).strip()

    def resolve(self, raw: str) -> tuple[str | None, str]:
        """把一个口语里的名字匹配到真实列，返回 (列名, 匹配方式)。"""
        name = self._clean(raw)
        if not name:
            return None, "empty"
        if name in self.meta:
            return name, "exact"
        hits = [c for c in self.names if name in c]
        if len(hits) == 1:
            return hits[0], "contains"
        hits = [c for c in self.names if c in name]
        if len(hits) == 1:
            return hits[0], "contains"
        # 语义桥：中文经济学概念 -> 英文缩写列（无 LLM 时的关键兜底）。
        for concept, hints in _CONCEPT_HINTS:
            if concept in raw:
                for hint in hints:
                    for c in self.names:
                        if hint.lower() in c.lower():
                            return c, "concept"
        # 模糊匹配只用于「研发人员占比 vs 研发人员比重」这种轻微写法的差异。
        # 长句（如「某个不存在的变量为」）即便与某列字面接近也不能认——那会把
        # 一句没识别出来的描述硬塞进设计里，正是"编造"的一种。
        if len(name) > 12:
            return None, "miss"
        scored = sorted(((SequenceMatcher(None, name, c).ratio(), c) for c in self.names), reverse=True)
        if scored and scored[0][0] >= 0.74 and abs(len(name) - len(scored[0][1])) <= 3:
            return scored[0][1], "fuzzy"
        return None, "miss"

    def find_group(self, phrase: str) -> tuple[str | None, str]:
        """「按东中西部划分」：先按列名匹配，再按列取值匹配。"""
        hit, how = self.resolve(phrase)
        if hit:
            return hit, how
        keys = _GROUP_VALUES.get(phrase, ())
        if keys:
            best: tuple[int, str] | None = None
            for c in self.names:
                vals = self.meta[c].get("values") or []
                score = sum(any(k in str(v) for v in vals) for k in keys)
                if score >= 2 and (best is None or score > best[0]):
                    best = (score, c)
            if best:
                return best[1], "values"
        return None, "miss"

    def find_fe(self, phrase: str) -> str | None:
        """「企业固定效应」：去后缀 -> 列名 -> 别名 -> 画像里的 id/time。"""
        p = re.sub(r"(固定效应|个体效应|时间效应|效应)$", "", self._clean(phrase))
        if not p:
            return None
        hit, _ = self.resolve(p)
        if hit:
            return hit
        # 「企业」会同时命中 企业编号/企业规模/企业年龄；固定效应要的是标识列，
        # 优先取画像里标成 group 的那一列，其次取取值最多的（id 的基数最高）。
        partial = [c for c in self.names if p in c]
        if partial:
            # 固定效应语境下，fe 角色的列优先；多个候选时取基数最高的（id 基数远高于规模）
            role_hits = [c for c in partial if self.meta[c].get("role") in {"fe", "group", "cluster"}]
            pool = role_hits or partial
            gid = self.guess.get("id")
            if gid in pool:
                return gid
            if len(pool) == 1:
                return pool[0]
            best = max(pool, key=lambda c: int(self.meta[c].get("n_unique") or 0))
            if int(self.meta[best].get("n_unique") or 0) >= 20:
                return best
        hints = _FE_ALIAS.get(p, ())
        for hint in hints:
            if hint in self.meta:
                return hint
        for hint in hints:
            matches = [c for c in self.names if hint.lower() in c.lower()]
            if len(matches) == 1:
                return matches[0]
            if matches:
                gid = self.guess.get("id")
                if gid in matches:
                    return gid
                for c in matches:
                    if self.kind(c) in {"cat", "text"}:
                        return c
        for key in ("id", "time"):
            gcol = self.guess.get(key)
            if gcol and any(h.lower() in str(gcol).lower() for h in hints):
                return gcol
        return None

    def values(self, col: str) -> list[str]:
        return [str(v) for v in (self.meta.get(col, {}).get("values") or [])]

    def kind(self, col: str) -> str:
        return str(self.meta.get(col, {}).get("kind") or "")


def _clauses(text: str) -> list[str]:
    return [s.strip() for s in _CLAUSE.split(str(text or "")) if s.strip()]


def _role_of(clause: str) -> str | None:
    for role, words in _ROLE_WORDS:
        if any(w in clause for w in words):
            if any(neg in clause for neg in _NEGATE.get(role, ())):
                continue
            return role
    return None


def _after_anchor(clause: str, words: tuple[str, ...]) -> str:
    """取触发词后面的内容；没找到就取整句（用于「因变量创新质量」这种无引导词写法）。"""
    for w in words:
        if w in clause:
            return clause.split(w, 1)[1]
    return clause


def _before_anchor(clause: str, words: tuple[str, ...]) -> str:
    for w in words:
        if w in clause:
            return clause.split(w, 1)[0]
    return ""


def _names(fragment: str) -> list[str]:
    return [p.strip() for p in _SPLIT_NAME.split(fragment) if p.strip()]


def _receipt(result: BriefResult, source: str, field: str, value: str, status: str, note: str = "") -> None:
    result.receipt.append({"source": source, "field": field, "value": value, "status": status, "note": note})


def _unresolved(result: BriefResult, source: str, field: str, value: str, reason: str) -> None:
    result.unresolved.append({"source": source, "field": field, "value": value, "reason": reason})


def parse_brief(
    text: str,
    columns: list[dict[str, Any]] | None = None,
    guess: dict[str, Any] | None = None,
) -> BriefResult:
    """把一段中文研究简述翻成研究设计。

    Args:
        text: 用户写的中文描述。
        columns: 上传数据的列画像（``inspect_data`` 的 ``columns``）。
        guess: 上传数据的自动推断（``inspect_data`` 的 ``guess``），用于兜底。

    Returns:
        :class:`BriefResult`，``design`` 可直接交给 ``Design.from_dict``。
    """
    cols = _Cols(columns or [], guess)
    result = BriefResult(design={})
    design = result.design
    plain = str(text or "").strip()
    if not plain:
        result.warnings.append("没有输入研究描述")
        return result

    outcome = str(guess.get("y") or "") or None
    outcome_from_text = False
    key: list[str] = []
    controls: list[str] = []
    fe: list[str] = []
    cluster: str | None = None
    mediators: list[str] = []
    iv: str | None = None
    weight: str | None = None
    het: list[dict[str, Any]] = []
    robust: list[dict[str, Any]] = []
    did: dict[str, Any] = {"enabled": False}
    clauses = _clauses(plain)

    # ---- 1. 变量角色：按小句判角色再取值 ---------------------------------
    for clause in clauses:
        role = _role_of(clause)
        if not role:
            continue
        words = dict(_ROLE_WORDS)[role]
        if role == "mediators":
            # 「检验研发人员占比的中介作用」：名字在「中介」之前，且带「的」字
            before = _before_anchor(clause, words)
            after = _after_anchor(clause, words)
            frag = before.rstrip("的") if before.strip() and before.strip() != clause.strip() else (after or before)
        elif role in {"outcome", "key"}:
            frag = _after_anchor(clause, words) or _before_anchor(clause, words)
        elif role == "fe":
            # 「企业固定效应和年份固定效应」：每个固定效应都要单独取前缀，
            # 不能用 after_anchor（它只取第一个「固定效应」后面的半句，会丢掉企业）。
            frag = "、".join(
                m.group(1).strip("按把将用以和及与，")
                for m in re.finditer(r"([^，。；、]{1,10}?)(?:固定效应|个体效应|时间效应)", clause)
            )
        else:
            frag = _after_anchor(clause, words)
        raws = _names(frag)
        if not raws:
            continue
        for raw in raws:
            if role == "fe":
                hit = cols.find_fe(raw)
                if hit and hit not in fe:
                    fe.append(hit)
                    _receipt(result, clause, "fe", hit, "alias" if hit != raw else "exact", raw)
                elif not hit:
                    _unresolved(result, clause, "fe", raw, "数据里找不到这个固定效应维度")
                continue
            hit, how = cols.resolve(raw)
            if not hit:
                _unresolved(result, clause, role, raw, "数据里没有这一列")
                continue
            if role == "outcome":
                if outcome and outcome != hit:
                    result.warnings.append(f"因变量由 {outcome} 改为 {hit}")
                    result.receipt = [r for r in result.receipt if not (r["field"] == "outcome" and r["status"] == "guess")]
                outcome = hit
                outcome_from_text = True
                _receipt(result, clause, role, hit, how, raw)
            elif role == "key":
                # 角色守卫：时间列（year）与个体 ID 列不该成为核心解释变量。
                # 规则版曾把「全要素生产率为核心解释变量」里的 year 误认成 key，
                # 静默跑出一个错误结果——这比不识别更糟，必须挡住。
                lowered = hit.lower()
                is_time_or_id = any(
                    h in lowered for h in _ROLE_HINTS["time"] + _ROLE_HINTS["id"]
                ) and cols.kind(hit) in {"num", "cat", "text"}
                if is_time_or_id:
                    _unresolved(result, clause, role, raw,
                                f"「{hit}」是时间/标识列，不适合作为核心解释变量")
                    continue
                # 只排除"已被文本确认的"因变量；guess 的 y 只是占位，
                # 别让它挡住用户明确指定的核心解释变量（曾把 tfp 误跳过→兜底成 year）。
                blocked_outcome = outcome if outcome_from_text else None
                if hit not in key and hit != blocked_outcome:
                    key.append(hit)
                    _receipt(result, clause, role, hit, how, raw)
            elif role == "controls":
                if hit not in controls and hit != outcome and hit not in key:
                    controls.append(hit)
                    _receipt(result, clause, role, hit, how, raw)
            elif role == "mediators":
                if hit not in mediators and hit != outcome and hit not in key:
                    mediators.append(hit)
                    _receipt(result, clause, role, hit, how, raw)
            elif role == "cluster":
                cluster = hit
                _receipt(result, clause, role, hit, how, raw)
            elif role == "iv":
                iv = hit
                _receipt(result, clause, role, hit, how, raw)
            elif role == "weight":
                weight = hit
                _receipt(result, clause, role, hit, how, raw)

    if not outcome_from_text and outcome and outcome in cols.meta:
        _receipt(result, "数据自动推断", "outcome", outcome, "guess", "用户未另行说明时沿用画像推断")

    # ---- 2. 异质性 -------------------------------------------------------
    # 「按X划分/分组」优先；其次才是「X的异质性」。先取前者，避免把
    # 「做基准回归和按东中西部划分的异质性」整句当成一个分组变量。
    het_by = re.compile(r"按(.{1,12}?)(?:划分|分组|区分|分类)")
    het_of = re.compile(r"(.{1,12}?)异质性")
    for clause in clauses:
        if "异质性" not in clause and "分组" not in clause:
            continue
        phrases = [m.group(1).strip() for m in het_by.finditer(clause)]
        if not phrases:
            phrases = [m.group(1).strip() for m in het_of.finditer(clause)]
        for phrase in phrases:
            phrase = phrase.strip("按的与和及做")
            if not phrase:
                continue
            hit, how = cols.find_group(phrase)
            if not hit:
                _unresolved(result, clause, "het", phrase, "找不到对应列或取值（如「东中西部」需数据里有东/中/西）")
                continue
            vals = cols.values(hit)
            binary = cols.kind(hit) == "bin" or (len(vals) == 2 and set(vals) <= {"0", "1"})
            mode = "binary" if binary else ("values" if len(vals) >= 3 else "median")
            spec: dict[str, Any] = {"var": hit, "mode": mode}
            if mode == "values":
                spec["values"] = vals
            if hit not in [h["var"] for h in het]:
                het.append(spec)
                _receipt(result, clause, "het", hit, how, f"按「{phrase}」划分，{mode} 模式")

    # ---- 3. 稳健性 -------------------------------------------------------
    for clause in clauses:
        if "稳健" not in clause and not any(w in clause for group, _, _ in _ROBUST_WORDS for w in group):
            continue
        for words, kind, needs_col in _ROBUST_WORDS:
            if not any(w in clause for w in words):
                continue
            item: dict[str, Any] = {"kind": kind}
            if needs_col:
                cand = re.search(r"(?:用|采用|以|把|将)([^，。；、]+?)(?:替换|替代|更换|作为工具变量)", clause)
                if not cand:
                    cand = re.search(r"(?:替换|替代|更换)(?:核心解释变量|解释变量|因变量|被解释变量)(?:为|成|:|：)([^，。；、]+)", clause)
                raw = (cand.group(1) if cand else "").strip()
                hit, how = cols.resolve(raw) if raw else (iv or None, "intent")
                if hit:
                    item["var"] = hit
                    _receipt(result, clause, "robust", hit, how, kind)
                else:
                    _unresolved(result, clause, f"robust.{kind}", raw or "（未指明列）", f"{kind} 需要指定一列，没能从话里认出来")
            if kind == "lag":
                m = re.search(r"滞后\s*(\d+)\s*期?", clause)
                item["order"] = int(m.group(1)) if m else 1
            if kind == "subsample_year":
                years = [int(y) for y in re.findall(r"((?:19|20)\d{2})", clause)]
                if len(years) >= 2:
                    item["year_min"], item["year_max"] = years[0], years[-1]
            if item not in robust:
                robust.append(item)
                _receipt(result, clause, "robust", kind, "intent", "识别到稳健性检验类型")

    # ---- 4. DID ----------------------------------------------------------
    did_clauses = [s for s in clauses if any(k in s for k in ("双重差分", "DID", "did", "政策冲击", "政策评估"))]
    if did_clauses:
        # 处理组常在相邻小句里说明（「做双重差分，以试点企业为处理组，政策年2013」），
        # 只用命中 DID 那一句会漏掉，所以把整段话都作为 DID 的搜索范围。
        did_text = plain
        treat = str(guess.get("treat") or "") or None
        m = re.search(r"(?:以|把|将|用)([^，。；、]{1,12}?)(?:作为|为)?处理组", did_text)
        if not m:
            m = re.search(r"([^，。；、]{1,12}?)作为处理组", did_text)
        if m:
            hit, how = cols.resolve(m.group(1))
            if hit:
                treat = hit
                _receipt(result, did_text, "did.treat", hit, how, m.group(1))
        if treat and treat in cols.meta:
            did = {"enabled": True, "treat": treat}
            _receipt(result, did_text, "did.enabled", "true", "intent", f"处理组 {treat}")
        else:
            _unresolved(result, did_text, "did.treat", treat or "（未指明）", "DID 需要一个 0/1 处理组列")
            did = {"enabled": True, "treat": None}
        years = [int(y) for y in re.findall(r"((?:19|20)\d{2})", did_text)]
        if years:
            did["policy_year"] = years[0]
            _receipt(result, did_text, "did.policy_year", str(years[0]), "intent", "")

    # ---- 5. 组装 design --------------------------------------------------
    if outcome is None:
        _unresolved(result, plain, "outcome", "（未指明）", "缺少被解释变量")
    if not key:
        fallback = next((c for c in cols.names if c != outcome and cols.kind(c) in {"num", "bin", "cat"}), None)
        if fallback:
            key = [fallback]
            _receipt(result, "兜底推断", "key", fallback, "guess", "用户未指明核心解释变量，取第一个数值列")

    design.update({
        "kind": "panel",
        "outcome": outcome,
        "key": key,
        "controls": controls,
        "fe": fe,
        "cluster": cluster,
        "mediators": mediators,
        "het": het,
        "robust": robust,
        "did": did,
    })
    if iv and not any(r["kind"] == "iv" for r in robust):
        robust.append({"kind": "iv", "var": iv})
    if weight:
        design["weight"] = weight

    # ---- 6. 组件意图：这句话要调动哪些实证模块 -----------------------------
    # 复用 orchestrator 的关键词表，保证"文字解析"与"中枢调度"是同一套规则，
    # 不在两处各写一份导致漂移。design 里也带一份，方便一次性提交。
    from . import orchestrator  # 局部导入：避免 brief 与中枢的模块初始化顺序耦合

    wanted = orchestrator.detect(plain)
    result.components = wanted
    if wanted:
        design["components"] = wanted
        names = "、".join(orchestrator.COMPONENTS[c].name for c in wanted)
        _receipt(result, plain, "components", names, "intent", ",".join(wanted))
    return result
