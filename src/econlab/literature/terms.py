r"""中文学术主题 → 英文检索词映射，提升 OpenAlex/Crossref 对中文选题的召回。

为什么用映射表而不是 LLM 实时翻译
----------------------------------
1. 经济学/管理学核心术语有稳定标准译法（产学研合作 → university-industry collaboration），
   映射表精确、零延迟、离线可用、无 API 成本。
2. LLM 翻译会产生非标准译法，反而降低学术库召回率。
3. 映射表可审计、可增删，用户能直接改本文件补充自己的术语。

覆盖范围
--------
- 本文选题相关术语（合作研发、创新质量、吸收能力等）
- 常用计量方法术语（固定效应、聚类稳健标准误、DID 等）
- 常见变量/机制术语（融资约束、数字化转型、薪酬差距等）

未命中的中文词保留原文；若不理想，用户可用 --topics 直接传英文主题。
"""

from __future__ import annotations

import re

# 精确术语映射：中文 → 英文学术检索词（优先长的、带语境的译法）
TERM_MAP: dict[str, str] = {
    # 核心选题
    "合作研发": "collaborative R&D",
    "产学研合作": "university-industry collaboration",
    "产学研": "university-industry",
    "创新质量": "innovation quality",
    "创新能力": "innovation capability",
    "创新绩效": "innovation performance",
    "企业创新": "firm innovation",
    "吸收能力": "absorptive capacity",
    "研发人员占比": "R&D personnel intensity",
    "研发强度": "R&D intensity",
    "合作广度": "R&D collaboration breadth",
    "知识基础": "knowledge base",
    "知识整合": "knowledge integration",
    "外部知识": "external knowledge",
    # 企业特征 / 异质性
    "国有企业": "state-owned enterprises",
    "非国有": "non-state-owned",
    "东部地区": "eastern region China",
    "中西部": "central and western China",
    "企业年龄": "firm age",
    "成熟企业": "mature firms",
    "年轻企业": "young firms",
    "企业规模": "firm size",
    "数字化转型": "digital transformation",
    "全球创新网络": "global innovation network",
    "融资约束": "financial constraints",
    "内部薪酬差距": "internal pay dispersion",
    "薪酬差距": "pay dispersion",
    "协同创新": "collaborative innovation",
    # 结果与变量
    "市场绩效": "market performance",
    "企业绩效": "firm performance",
    "专利质量": "patent quality",
    "被引次数": "citation count",
    "全要素生产率": "total factor productivity",
    # 政策 / 冲击
    "地方产业扶持政策": "local industrial policy",
    "产业扶持": "industrial policy",
    "试点企业": "pilot firms",
    "政策冲击": "policy shock",
    "政策效应": "policy effect",
    # 计量方法
    "固定效应": "fixed effects",
    "聚类稳健标准误": "cluster-robust standard errors",
    "双向固定效应": "two-way fixed effects",
    "双重差分": "difference-in-differences",
    "工具变量": "instrumental variables",
    "中介效应": "mediation effect",
    "调节作用": "moderating effect",
    "稳健性检验": "robustness check",
    "异质性": "heterogeneity",
    "内生性": "endogeneity",
    "面板数据": "panel data",
    "bootstrap": "bootstrap",
    # 理论视角
    "知识基础观": "knowledge-based view",
    "交易成本": "transaction cost",
    "资源基础观": "resource-based view",
    "代理人": "agent",
}

def translate_topic(topic: str) -> str:
    """把中文主题转成英文检索词；无映射时保留原词。

    策略：按映射表的键长降序替换（先替换长术语，避免「产学研」抢先
    匹配掉「产学研合作」）。未命中的中文片段保留原文，让 OpenAlex
    的多语种索引仍有机会命中。
    """
    result = topic
    for cn in sorted(TERM_MAP, key=len, reverse=True):
        if cn in result:
            result = result.replace(cn, TERM_MAP[cn])
    # 清理：多个空格、残留标点
    result = re.sub(r"[、，,]+", " ", result)
    result = re.sub(r"\s+", " ", result).strip()
    return result


def translate_topics(topics: list[str]) -> list[str]:
    """批量翻译，去重保序。"""
    out: list[str] = []
    for t in topics:
        en = translate_topic(t)
        if en and en not in out:
            out.append(en)
    return out
