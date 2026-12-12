"""写作层文献检索工具：LLM function calling 链路回归。

覆盖三件事：
1. 工具协议：LLM 可自主发起 search_literature 调用，新 cite 键被保真校验放行；
2. 只有正文真用到的键才被收集为 bibitem，未用不写入；
3. 检索失败/模型不支持 tools 时优雅降级，不编造文献。
"""

from __future__ import annotations

import json

import pytest

from econlab.writing import lit_tools, writer as W


class FakeStudy:
    keywords = "合作研发；创新质量"
    title = "合作研发与企业创新质量"
    has_truth = False


def _entry(key="cohen1990", title="Absorptive capacity"):
    from econlab.literature import BibEntry

    return BibEntry(
        key=key, authors=["Cohen, W.", "Levinthal, D."], year="1990",
        title=title, journal="Administrative Science Quarterly",
        volume="35", issue="1", pages="128-152",
    )


# ---------------------------------------------------------------------------
# 1. 工具本身
# ---------------------------------------------------------------------------

def test_tool_definition_shape():
    fn = lit_tools.SEARCH_LITERATURE_TOOL["function"]
    assert fn["name"] == "search_literature"
    assert "topics" in fn["parameters"]["properties"]


def test_search_literature_returns_controlled_keys(monkeypatch):
    """核验通过的候选才返回，且键与 bibitem 一一对应。"""
    from econlab.literature import SearchHit

    hit_ok = SearchHit(entry=_entry("cohen1990"), source="OpenAlex")
    hit_bad = SearchHit(entry=_entry("ghost2020", title="Fake"), source="OpenAlex")

    def fake_search(topics, **kwargs):
        return [hit_ok, hit_bad]

    class FakeReport:
        results = [
            {"key": "cohen1990", "status": "verified"},
            {"key": "ghost2020", "status": "not_found"},
        ]

    # lit_tools 在函数内 from ..literature import ...，给源模块打桩即可
    import econlab.literature as L

    monkeypatch.setattr(L, "search_topics", fake_search)
    monkeypatch.setattr(L, "verify_bibliography", lambda entries, **k: FakeReport())

    res = lit_tools.search_literature(["absorptive capacity"])
    assert res.cite_keys == {"cohen1990"}
    assert "cohen1990" in res.bibitems
    assert "\\cite{cohen1990}" in res.content
    assert "ghost2020" not in res.content
    assert "cohen1990" in res.bibitems["cohen1990"]


def test_search_literature_failure_degrades(monkeypatch):
    """检索抛异常时返回空清单并说明，绝不编造文献。"""
    import econlab.literature as L

    def boom(*a, **k):
        raise RuntimeError("429 rate limit")

    monkeypatch.setattr(L, "search_topics", boom)
    res = lit_tools.search_literature(["anything"])
    assert res.cite_keys == set()
    assert "泛指" in res.content
    assert "429" in res.content or "RuntimeError" in res.content


# ---------------------------------------------------------------------------
# 2. function calling 协议
# ---------------------------------------------------------------------------

def test_llm_complete_with_tools_executes_and_collects(monkeypatch):
    """LLM 先请求工具，再输出正文；工具返回的键被收集。"""
    calls = {"n": 0}

    def fake_chat(*, messages, tools=None, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "function": {
                        "name": "search_literature",
                        "arguments": json.dumps({"topics": ["absorptive capacity"]}),
                    },
                }],
            }
        # 确认 tool 结果确实回灌到 messages
        assert any(m.get("role") == "tool" for m in messages)
        return {"content": "基于知识基础观，企业吸收能力影响创新。\\cite{cohen1990}。"}

    monkeypatch.setattr(W, "_chat_completion", fake_chat)

    def executor(name, args):
        assert name == "search_literature"
        return lit_tools.LiteratureToolResult(
            content="- \\cite{cohen1990}：Cohen（1990）...",
            cite_keys={"cohen1990"},
            bibitems={"cohen1990": "\\bibitem{cohen1990} ..."},
        )

    text, bibs, keys = W._llm_complete_with_tools(
        base="http://x", key="k", model="m", prompt="p", temperature=0.5,
        tools=[lit_tools.SEARCH_LITERATURE_TOOL], tool_executor=executor,
    )
    assert calls["n"] == 2
    assert "cohen1990" in text
    assert keys == {"cohen1990"}
    assert "cohen1990" in bibs


def test_llm_complete_with_tools_fallback_no_tools(monkeypatch):
    """模型不支持 tools（首个请求抛错）时退化为普通补全。"""
    calls = {"n": 0}

    def fake_chat(*, messages, tools=None, **kwargs):
        calls["n"] += 1
        if tools is not None and calls["n"] == 1:
            raise RuntimeError("400 tools unsupported")
        return {"content": "普通改写正文"}

    monkeypatch.setattr(W, "_chat_completion", fake_chat)
    text, bibs, keys = W._llm_complete_with_tools(
        base="http://x", key="k", model="m", prompt="p", temperature=0.5,
        tools=[lit_tools.SEARCH_LITERATURE_TOOL], tool_executor=lambda *a: None,
    )
    assert text == "普通改写正文"
    assert bibs == {} and keys == set()


# ---------------------------------------------------------------------------
# 3. 主题构造
# ---------------------------------------------------------------------------

def test_topics_from_study_dedup_and_cap():
    got = lit_tools.topics_from_study(
        FakeStudy(), {"outcome": "创新质量", "key": ["合作研发"]}
    )
    assert "合作研发" in got
    assert "创新质量" in got
    assert len(got) == len(set(got))
    assert len(got) <= 5


# ---------------------------------------------------------------------------
# 4. writer 集成：新 cite 键放行 + bibitem 收集
# ---------------------------------------------------------------------------

def test_writer_collects_new_bibitems_for_lit_section(monkeypatch):
    """文献述评章：LLM 用工具键写入正文后，new_bibitems 收集到该文献。"""
    monkeypatch.setenv("EVAL_LLM_API_KEY", "test-key")
    monkeypatch.setenv("EVAL_LLM_BASE_URL", "http://unused")

    responses = {"n": 0}

    def fake_chat(*, messages, tools=None, **kwargs):
        responses["n"] += 1
        has_tool_msg = any(m.get("role") == "tool" for m in messages)
        if tools and not has_tool_msg and responses["n"] == 1:
            # 首次：发起工具调用
            return {"content": None, "tool_calls": [{
                "id": "c1",
                "function": {"name": "search_literature",
                             "arguments": json.dumps({"topics": ["absorptive capacity"]})},
            }]}
        # 正文：带工具返回的新 cite 键；需 >80 字符以过保真长度校验
        return {"content": (
            "基于知识基础观与吸收能力理论，既有研究表明企业识别、消化并二次开发外部知识的"
            "能力差异，会系统性地影响其创新产出的质量与稳定性，而不只是改变研发投入的规模；"
            "这种能力积累具有路径依赖特征。\\cite{cohen1990}。"
        )}

    monkeypatch.setattr(W, "_chat_completion", fake_chat)

    def fake_exec(name, args):
        return lit_tools.LiteratureToolResult(
            content="- \\cite{cohen1990}：...",
            cite_keys={"cohen1990"},
            bibitems={"cohen1990": "\\bibitem{cohen1990} Cohen (1990)."},
        )

    # 让工具执行走我们的假执行器
    real_tools = W._llm_complete_with_tools

    def patched_tools(**kwargs):
        kwargs["tool_executor"] = fake_exec
        return real_tools(**kwargs)

    monkeypatch.setattr(W, "_llm_complete_with_tools", patched_tools)

    w = W.make_writer(enabled=True)
    assert w is not None
    sections = {"文献述评": "既有研究讨论了吸收能力与创新。"}
    result = w(sections, FakeStudy(), {})
    assert "cohen1990" in result.new_bibitems
    assert "cohen1990" in result.sections["文献述评"]
