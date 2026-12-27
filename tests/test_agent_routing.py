"""Tests for conservative publication routing."""

from types import SimpleNamespace

from backend.app.agent.routing import (
    explicit_catalog_request,
)

from backend.app.agent.workflow import (
    ResearchAgent,
)

from backend.app.agent.llm import (
    LanguageModelError,
)


def test_explicit_search():

    result = explicit_catalog_request(
        "Find three publications about machine learning "
        "in the catalog. Give each title and a short description."
    )

    assert result == {
        "query": "machine learning",
        "limit": 3,
    }


def test_short_search():

    assert explicit_catalog_request(
        "Find three machine learning publications."
    ) == {
        "query": "machine learning",
        "limit": 3,
    }


def test_other_topics():

    assert explicit_catalog_request(
        "Search for five papers about protein folding."
    ) == {
        "query": "protein folding",
        "limit": 5,
    }


def test_no_overriding_general_or_complex_requests():

    questions = [
        "What is machine learning?",
        "Write a Python neural network.",
        "Find three scientific publications.",
        "Find three papers about my research interests.",
        "Find three papers about the latest AI models.",
        "Find twenty papers about genetics.",
        "Find 100 papers about genetics.",
        "Compare these two publications.",
        "What are my recommendations?",
    ]

    for question in questions:

        assert (
            explicit_catalog_request(question)
            is None
        )


def search_tool(name, arguments):

    assert name == "search_catalog"

    assert arguments == {
        "query": "machine learning",
        "limit": 3,
    }

    return {
        "status": "ok",

        "tool": name,

        "data": {
            "query": arguments["query"],

            "publications": [
                {
                    "paper_id": 42,
                    "title": "Example learning research",

                    "abstract": {
                        "text": (
                            "The study evaluates "
                            "a learning algorithm."
                        ),
                    },
                },
            ],
        },
    }


class NoModel:

    def chat(self, messages, tools=None):

        raise AssertionError(
            "Quick search should not invoke the model."
        )


def test_quick_search_without_model():

    result = ResearchAgent(
        search_tool,
        NoModel(),
    ).ask(
        "Find three papers about machine learning.",
        response_mode="evidence",
    )

    assert result["routing"] == "explicit_catalog"

    assert result["status"] == "evidence_only"

    assert result["metrics"]["model_calls"] == 0

    assert result["metrics"]["tool_calls"] == 1

    assert result["sources"][0]["paper_id"] == 42


def test_direct_search_and_synthesis():

    class Model:

        def chat(self, messages, tools=None):

            assert tools is None

            assert "Example learning research" in (
                messages[-1]["content"]
            )

            return SimpleNamespace(
                content=(
                    "The study evaluates "
                    "a learning algorithm [P42]."
                ),

                tool_calls=[],
                input_tokens=100,
                output_tokens=30,
            )

    result = ResearchAgent(
        search_tool,
        Model(),
    ).ask(
        "Find three papers about machine learning.",
        response_mode="auto",
    )

    assert result["status"] == "completed"

    assert result["answer_kind"] == "research"

    assert result["routing"] == "explicit_catalog"

    assert result["metrics"]["model_calls"] == 1

    assert len(result["sources"]) == 1


def test_synthesis_failure_preserves_search():

    class FailedModel:

        def chat(self, messages, tools=None):

            raise LanguageModelError(
                "Generation token limit reached."
            )

    result = ResearchAgent(
        search_tool,
        FailedModel(),
    ).ask(
        "Find three papers about machine learning.",
        response_mode="auto",
    )

    assert result["status"] == "evidence_only"

    assert result["metrics"]["model_failures"] == 1

    assert "[P42]" in result["answer"]

    assert len(result["sources"]) == 1
