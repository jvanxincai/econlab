"""评测规则的单一真相源。

借鉴 daimax-appbench 的做法：权重、阈值、容差、罚分集中在这里，
case 里只放"预期答案 / 预期分块 ID / 预期文档 ID"，不散落判分参数。
改阈值只改本文件，所有 case 立即生效。
"""

from __future__ import annotations

METRIC_ORDER = [
    "result_hit_rate",
    "term_hit_rate",
    "numeric_exactness",
    "claim_traceability",
    "gate_pass_rate",
    "structure_compliance",
    "faithfulness",
    "rewrite_quality_pairwise",
]

METRIC_LABELS = {
    "result_hit_rate": "结果文件命中率（预期文档 ID）",
    "term_hit_rate": "系数行命中率（预期分块 ID）",
    "numeric_exactness": "数值精确一致率",
    "claim_traceability": "主张可追溯率",
    "gate_pass_rate": "硬伤门禁通过率",
    "structure_compliance": "结构合规率",
    "faithfulness": "文本忠实度",
    "rewrite_quality_pairwise": "改写质量（成对比较）",
}

LAYER = {
    "result_hit_rate": "检索层",
    "term_hit_rate": "检索层",
    "numeric_exactness": "检索层",
    "claim_traceability": "上下文层",
    "gate_pass_rate": "生成层",
    "structure_compliance": "生成层",
    "faithfulness": "上下文层",
    "rewrite_quality_pairwise": "生成层",
}

# 证据层 4 × 15% = 60%；文本层 4 × 10% = 40%
WEIGHTS = {
    "result_hit_rate": 0.15,
    "term_hit_rate": 0.15,
    "numeric_exactness": 0.15,
    "claim_traceability": 0.15,
    "gate_pass_rate": 0.10,
    "structure_compliance": 0.10,
    "faithfulness": 0.10,
    "rewrite_quality_pairwise": 0.10,
}

# 目标值来自 docs/eval-design.md；用于判断"可以毕业成回归集"的门槛
TARGETS = {
    "result_hit_rate": 0.95,
    "term_hit_rate": 0.90,
    "numeric_exactness": 0.90,
    "claim_traceability": 0.85,
    "gate_pass_rate": 0.90,
    "structure_compliance": 0.95,
    "faithfulness": 0.85,
    "rewrite_quality_pairwise": 0.70,
}

DEFAULT_TOLERANCE = {
    "coef_rel": 1e-9,
    "se_rel": 1e-9,
    "n_abs": 0,
}

# 硬伤门禁：批注体残留、编造引用、数字不一致、结构缺失
FORBIDDEN_ANNOTATIONS = ["解读：", "分析：", "建议："]
FABRICATED_CITE = r"[\u4e00-\u9fa5]{2,4}（\d{4}）"
REQUIRED_SECTIONS = [
    "文献述评",
    "数据与变量",
    "实证策略",
    "基准结果",
    "结论",
]
RESULT_REQUIRED_KEYS = ["schema_version", "table_id", "terms", "content_sha256"]

# ---- 专业性门禁（B 定位，与 src/econlab/writing/contracts.py 同一套词表）----
import re as _re  # noqa: E402

from econlab.writing.contracts import BANNED_PHRASES as _CONTRACT_BANNED  # noqa: E402

# 恒开检查：这些措辞在任何文本 case 的候选里都不该出现
PRO_BANNED_GROUPS = ("套话", "辩护口吻", "工程贡献")
PRO_BANNED = [p for g in PRO_BANNED_GROUPS for p in _CONTRACT_BANNED[g]]
PRO_PLACEHOLDER_PHRASES = [p for p in _CONTRACT_BANNED["占位符"] if "{" not in p]
PRO_PLACEHOLDER_RE = _re.compile(r"若干.{0,6}构成的面板")
# 作者年份引用的西文人名；候选里出现的名字必须能在文末文献表找到，否则是孤儿引用
PRO_NAME_RE = _re.compile(
    r"\(([A-Z][A-Za-z\-]+(?: et al\.| and [A-Z][A-Za-z\-]+)?),? ?\d{4}\)"
    r"|([A-Z][A-Za-z\-]+(?: et al\.)?) \(\d{4}\)"
)
# 按例开关检查（expected.prof_flags）：固定 DID 基准的因果表述与真值叙事是合法的，
# 只有 case 显式声明禁止时才检查
PRO_STRONG_CAUSAL = ("导致", "致使", "必将", "归因于", "因果效应", "净效应", "会使", "将会使")
PRO_LISTING_RE = _re.compile(r"[A-Z][A-Za-z\-]+ et al\. \(\d{4}\) (?:发现|指出|表明)")
PRO_LISTING_MIN = 2

# 改写质量四维度，借鉴 RewriteJudge 的人工标注维度
REWRITE_DIMENSIONS = {
    "meaning_preservation": 0.35,
    "expression_improvement": 0.20,
    "appropriate_transformation": 0.20,
    "naturalness": 0.25,
}

# 偏置审计：长度差超过该比例的对计入 bias_score；超过 BIAS_LIMIT 则本轮评审无效
LENGTH_BIAS_RATIO = 0.30
BIAS_LIMIT = 0.10

# case 判定阈值
CASE_PASS = 0.80
NEGATIVE_REJECT = 0.20

# 回归集"毕业"门槛：连续多轮 pass^k 超过该值才可进 CI
REGRESSION_GRADUATION = 0.95
