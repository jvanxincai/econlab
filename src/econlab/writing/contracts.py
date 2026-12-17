"""保真契约：写作层不得越过的边界，单一真相源。

借鉴 Lugas 的"锁定区 + 主张强度"、academic-writing-assistant 的"保真契约"、
econ-management-paper-polish 的"方法安全层"。这里只放**声明与判定**，不做文本检查
（检查在 guard.py），也不生成文字（生成在 writer.py）。

三条主线：
1. 保真——数字/引用/否定/因果方向/主张强度是锁定区；
2. 证据边界——每个 claim 绑定 evidence id，措辞强度随证据降级；
3. 结构逻辑——综述按缺口链、结论按"发现—边界—含义"，禁用套话与辩护口吻。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# ------------------------------------------------------------------ 来源/定位
# B 定位：正文按标准实证论文口吻写；合成数据的说明下沉到数据节与附录，
# 并在首页显著位置标注"演示数据"。 Study.data_source 决定切换。

SYNTHETIC = "synthetic"
UPLOAD = "upload"


@dataclass(frozen=True)
class SourcePolicy:
    """按数据来源切换写作口径。"""

    source: str
    demo_banner: str
    data_note: str
    allow_truth_talk: bool  # 正文能否出现"与真值对照"这类话

    @classmethod
    def for_study(cls, study: Any) -> "SourcePolicy":
        src = getattr(study, "data_source", SYNTHETIC) or SYNTHETIC
        has_truth = bool(getattr(study, "has_truth", False))
        if src == SYNTHETIC or has_truth:
            return cls(
                source=SYNTHETIC,
                demo_banner="演示数据：本文使用合成面板，结论用于展示估计流程",
                data_note="本文使用按已知数据生成过程构造的合成面板",
                allow_truth_talk=False,  # B 定位：真值不进正文
            )
        return cls(
            source=UPLOAD,
            demo_banner="",
            data_note="本文使用作者提供的面板数据",
            allow_truth_talk=False,
        )

    @property
    def is_demo(self) -> bool:
        return self.source == SYNTHETIC


# ------------------------------------------------------------------ 锁定区
@dataclass
class LockedZone:
    """写作层不得改动的字段：来自估计结果，而非模型措辞。"""

    numbers: set[str] = field(default_factory=set)      # 三位小数的系数/标准误
    identifiers: set[str] = field(default_factory=set)  # 结果文件 id、变量列名
    citations: set[str] = field(default_factory=set)     # 允许的引用键
    evidence: dict[str, str] = field(default_factory=dict)  # claim id -> 来源 spec

    def merge(self, other: "LockedZone") -> None:
        self.numbers |= other.numbers
        self.identifiers |= other.identifiers
        self.citations |= other.citations
        self.evidence.update(other.evidence)


_NUM3 = re.compile(r"-?\d+\.\d{3}")


def extract_locked(results_dir: Any, *, specs: list[str] | None = None) -> LockedZone:
    """从 results/*.json 抽取锁定区。

    只收集三位小数的数值——正文展示精度与之一致；整数样本量另收。
    """
    import json
    from pathlib import Path

    d = Path(results_dir)
    zone = LockedZone()
    files = sorted(d.glob("*.json"))
    if specs:
        files = [d / f"{s}.json" for s in specs if (d / f"{s}.json").exists()]
    def walk(obj: Any) -> None:
        """递归收集任意层级的浮点数——系数、标准误、描述统计均值/标准差、
        相关系数、检验统计量都在其中。只比对三位小数展示精度。"""
        if isinstance(obj, bool):
            return
        if isinstance(obj, float):
            zone.numbers.add(f"{obj:.3f}")
        elif isinstance(obj, int):
            zone.numbers.add(str(obj))
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    for path in files:
        if path.name.startswith("_"):
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        spec = path.stem
        zone.identifiers.add(spec)
        for term, row in (raw.get("terms") or {}).items():
            zone.identifiers.add(term)
            zone.evidence[f"C_{spec}_{term}"] = spec
        walk(raw)
    return zone


# ------------------------------------------------------------------ 主张强度
# 借鉴 Lugas 的 claim_strength( tentative/bounded/assertive/causal ) 与 evidence_requirement。
# 键是中文措辞，值是它允许的最低证据等级。级别：none < contextual < observational < direct < causal。
CLAIM_STRENGTH: dict[str, str] = {
    # 相关/温和——任何面板关联都可用
    "相关": "observational",
    "关联": "observational",
    "联系": "observational",
    "存在差异": "observational",
    "伴随": "observational",
    # 有界断言——固定效应 + 稳健性后可用
    "显著": "direct",
    "稳健": "direct",
    "提高": "direct",
    "降低": "direct",
    "改善": "direct",
    # 因果——需外生识别（DID/IV/RD），否则禁止
    "导致": "causal",
    "致使": "causal",
    "归因于": "causal",
    "源于": "causal",
    "因果效应": "causal",
    "净效应": "causal",
    "促进": "causal",
    "抑制": "causal",
    "推动": "causal",
    "拉动": "causal",
    "提升了": "causal",
    "降低了": "causal",
    "使": "causal",
}

CAUSAL_EVIDENCE_KINDS = {"did", "iv", "rd", "event", "placebo"}


# 单字「使」的精确判定：CLAIM_STRENGTH 把「使」列为因果词，但若用裸子串匹配，
# 中文高频词「使用 / 即使 / 促使」会全部误伤——只做固定效应（observational）的
# 论文里「本文使用双向固定效应」这类正常句子会被判 causal_overreach(high) 并回退。
# 规则：只有「使」后（隔最多 12 字宾语）出现明确结果动词才算因果断言；
# 「使用」「即使 X 使」「促使」等非因果构词排除，其余仍按结果动词判定。
_RESULT_VERB = re.compile(r"提高|降低|提升|下降|增加|减少|上升|回落|改善|恶化|增长|收缩|扩大|变得|趋于")


def is_causal_use_of_shi(text: str) -> bool:
    """判断文本中是否存在因果断言性的「使」（而非「使用/即使/促使」）。"""
    for m in re.finditer("使", text):
        i = m.start()
        if text[i + 1:i + 2] == "用":  # 使用
            continue
        if text[i - 1:i] in ("即", "促", "纵", "假", "设", "倘"):  # 即使/促使/纵使…
            continue
        if _RESULT_VERB.search(text[i + 1:i + 13]):
            return True
    return False


# ------------------------------------------------------------------ 因果断言语境
# 门禁早期用裸子串匹配因果词，把三类合规写法误判成 causal_overreach(high)：
# ① 否定/条件句（「要被解释为因果效应，需要条件独立假设成立」）；
# ② 假说命题（「假说1：tfp 能够促进……」——CSSCI 理论章的标准写法）；
# ③ 文献转述（「李雪松等（2022）发现……提升了……」——观点归属明确）。
# 这些都不是本文对自身数据的因果断言。门禁与改写层共用本函数，
# 保证「检测器判越界」与「改写层需降级」两个判断完全一致。
_NEGATION_MARKERS = (
    "不能", "不得", "不应", "不宜", "不是", "并非", "而非", "避免", "未必", "难以",
    "要被解释", "需要条件", "条件独立", "过度声明", "而不用", "一律使用", "谨慎", "说成",
)
_HYPOTHESIS_RE = re.compile(r"假说\s*\d+\s*[:：]")
_CITED_YEAR_RE = re.compile(r"(?:等)?[（(](?:19|20)\d{2}[)）]")
_ATTRIBUTION_VERBS = ("发现", "指出", "表明", "证实", "认为", "显示")


def _cx_sentences(text: str) -> list[str]:
    """按中文句末标点切句；因果词只在所在句内判定语境。"""
    return [s for s in re.split(r"(?<=[。！？；])", text) if s.strip()]


def is_causal_assertion(text: str, word: str) -> bool:
    """文本中是否存在由 ``word`` 构成的真实因果断言（已排除合规语境）。

    供门禁（避免误报）与写作层（触发措辞降级）共用，二者判定必须一致。
    """
    for sent in _cx_sentences(text):
        if word == "使":
            if not is_causal_use_of_shi(sent):
                continue
        elif word not in sent:
            continue
        if _HYPOTHESIS_RE.search(sent):
            continue
        if any(m in sent for m in _NEGATION_MARKERS):
            continue
        if _CITED_YEAR_RE.search(sent) and any(v in sent for v in _ATTRIBUTION_VERBS):
            continue
        return True
    return False


def max_allowed_strength(plan: dict[str, Any]) -> str:
    """本次运行实际做了什么识别，决定正文最高能用到哪个强度。"""
    if plan.get("t7") or plan.get("did"):  # 外生冲击 DID
        return "causal"
    if any(str(x.get("kind", "")).startswith("iv") for x in plan.get("t4") or []):
        return "causal"
    if plan.get("t4") and len(plan.get("t4")) > 1:
        return "direct"
    return "observational"


# ------------------------------------------------------------------ 禁用词表
# 三类：套话（空泛表态）、辩护口吻（替方法自辩）、工程贡献（把可复现当学术贡献）。
BANNED_PHRASES: dict[str, list[str]] = {
    "套话": [
        "值得注意的是", "多姿多彩的画卷", "具有重要意义", "众所周知",
        "不难看出", "显而易见", "毋庸置疑",
    ],
    "辩护口吻": [
        "这不是妥协", "而是方法上的选择", "被反复强调", "这正是本文用",
        "这一点在近年",
    ],
    "工程贡献": [
        "任意数字均可反查", "全部表格与正文数字由同一套结果文件生成",
        "保证了研究过程的完全可复现", "数据哈希", "反查至估计式",
    ],
    "占位符": [
        "若干家庭构成的面板", "若干企业构成的面板", "若干{unit_label}构成的面板",
        "TODO", "待补充", "__", "%%",
    ],
}

# 文献述评：禁止"作者A…作者B…"的报菜名；要求缺口链三段齐全。
GAP_CHAIN_MARKERS = ["缺口", "不足", "尚未", "却少", "本文", "本文填补", "本文考察"]


def all_banned() -> list[str]:
    return [p for group in BANNED_PHRASES.values() for p in group]


# ------------------------------------------------------------------ 数值容差
# 正文展示三位小数；同一数值在不同章节必须一致（治 0.193 / 0.180 打架）。
ROUND_DIGITS = 3
FLOAT_TOL = 1e-6
