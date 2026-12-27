"""Deterministic orchestration and citation tests."""

from types import SimpleNamespace

import pytest

from backend.app.agent.evidence import (
    compact_result,
    validate_citations,
    encode,
)

from backend.app.agent.llm import normalize_message

from backend.app.agent.workflow import (
    ResearchAgent,
    MAX_TOOL_CALLS,
    MAX_TOOL_ROUNDS,
)


def call(name="search_catalog", arguments=None):

    return {
        "type": "function",
        "function": {
            "name": name,
            "arguments": (
                arguments
                if arguments is not None
                else {
                    "query": "machine learning",
                    "limit": 3,
                }
            ),
        },
    }


def reply(content="", calls=None):

    return SimpleNamespace(
        content=content,
        tool_calls=calls or [],
        input_tokens=100,
        output_tokens=20,
    )


class FakeProvider:

    def __init__(self, replies):

        self.replies = iter(replies)
        self.requests = []

    def chat(self, messages, tools=None):

        self.requests.append({
            "messages": messages,
            "tools": tools,
        })

        return next(self.replies)


def search_result():

    return {
        "status": "ok",
        "tool": "search_catalog",
        "data": {
            "query": "machine learning",
            "publications": [
                {
                    "paper_id": 42,
                    "title": "Example learning research",
                    "evidence_type": "abstract",
                    "abstract": {
                        "text": (
                            "The study examines "
                            "a learning algorithm."
                        ),
                    },
                    "retrieval_score": 0.8,
                },
            ],
        },
    }


def successful_tool(name, arguments):

    return search_result()


def test_reasoning_marker_cleanup():

    message = normalize_message({
        "role": "assistant",
        "content": (
            "Internal reasoning</think>"
            "Final scientific answer."
        ),
    })

    assert message["content"] == (
        "Final scientific answer."
    )


def test_end_to_end_tool_execution():

    provider = FakeProvider([
        reply(calls=[call()]),
        reply("This study examines learning [P42]."),
    ])

    result = ResearchAgent(
        successful_tool,
        provider,
    ).ask("Find learning research.")

    assert result["status"] == "completed"

    assert result["metrics"]["tool_calls"] == 1

    assert result["metrics"]["model_calls"] == 2

    assert result["sources"][0]["paper_id"] == 42

    assert result["activity"][0]["tool"] == "search_catalog"

    messages = provider.requests[1]["messages"]

    assert messages[-1]["role"] == "tool"

    assert "Example learning research" in (
        messages[-1]["content"]
    )


def test_unknown_citation_rejected():

    provider = FakeProvider([
        reply(calls=[call()]),
        reply("An invented publication [P999999]."),
    ])

    result = ResearchAgent(
        successful_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "evidence_only"

    assert "[P999999]" not in result["answer"]

    assert "[P42]" in result["answer"]


def test_missing_citation_rejected():

    provider = FakeProvider([
        reply(calls=[call()]),
        reply("This research is useful."),
    ])

    result = ResearchAgent(
        successful_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "evidence_only"


def test_no_retrieval_no_scientific_answer():

    provider = FakeProvider([
        reply("An unsupported scientific answer."),
    ])

    result = ResearchAgent(
        successful_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "insufficient_evidence"

    assert result["sources"] == []

    assert result["metrics"]["tool_calls"] == 0


def test_bounded_tool_loop():

    calls = [
        call(arguments={
            "query": f"scientific topic {i}",
            "limit": 1,
        })
        for i in range(10)
    ]

    provider = FakeProvider([
        reply(calls=calls),
        reply("Retrieved publication [P42]."),
    ])

    result = ResearchAgent(
        successful_tool,
        provider,
    ).ask("Find research.")

    assert result["metrics"]["tool_calls"] == MAX_TOOL_CALLS

    assert result["metrics"]["tool_rounds"] <= MAX_TOOL_ROUNDS

    assert provider.requests[-1]["tools"] is None


def test_repeated_calls_not_executed_again():

    executed = []

    def run_tool(name, arguments):

        executed.append(name)

        return search_result()

    provider = FakeProvider([
        reply(calls=[call()]),
        reply(calls=[call()]),
        reply("Retrieved publication [P42]."),
    ])

    result = ResearchAgent(
        run_tool,
        provider,
    ).ask("Find research.")

    assert len(executed) == 1

    assert result["activity"][1]["status"] == "error"

    assert result["metrics"]["tool_rounds"] == 2


def test_tool_failure_handled():

    def failed_tool(name, arguments):

        return {
            "status": "error",
            "error": "Test provider unavailable.",
        }

    provider = FakeProvider([
        reply(calls=[call()]),
        reply("Unsupported answer."),
    ])

    result = ResearchAgent(
        failed_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "insufficient_evidence"

    assert result["activity"][0]["status"] == "error"


def test_compact_evidence_budget():

    raw = search_result()

    raw["data"]["publications"] = [
        {
            "paper_id": i,
            "title": "Scientific title " * 200,
            "abstract": {
                "text": "Scientific evidence " * 5000,
            },
        }
        for i in range(10)
    ]

    compact = compact_result(raw)

    assert len(encode(compact)) <= 4200

    assert len(compact["publications"]) <= 10


def test_citation_validation():

    references = {"P42": {}}

    assert validate_citations(
        "Scientific evidence [P42].",
        references,
    )["valid"]

    assert not validate_citations(
        "Unknown evidence [P43].",
        references,
    )["valid"]


def test_invalid_question():

    agent = ResearchAgent(
        successful_tool,
        FakeProvider([]),
    )

    with pytest.raises(ValueError):

        agent.ask("")


def test_full_text_excerpt_offset():

    raw = {
        "status": "ok",
        "tool": "get_full_text",
        "data": {
            "status": "available",
            "paper_id": 42,
            "reference": "P42",
            "title": "Example licensed article",
            "text": "A" * 12000,
            "offset": 100,
            "total_characters": 20000,
            "next_offset": 12100,
        },
    }

    compact = compact_result(raw)

    assert len(compact["text"]) == 2000

    assert compact["next_offset"] == 2100

    assert compact["evidence_type"] == (
        "licensed_article_excerpt"
    )


def test_empty_search_does_not_support_answer():

    def empty_tool(name, arguments):

        return {
            "status": "ok",
            "tool": "search_catalog",
            "data": {
                "query": "unknown topic",
                "publications": [],
            },
        }

    provider = FakeProvider([
        reply(calls=[call()]),
        reply("Unsupported scientific findings."),
    ])

    result = ResearchAgent(
        empty_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "insufficient_evidence"

    assert result["sources"] == []
