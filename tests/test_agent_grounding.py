"""Evidence validation, quick mode and failure recovery."""

from types import SimpleNamespace

import pytest

from backend.app.agent.evidence import (
    validate_citations,
    assess_answer,
    collect_references,
    merge_references,
    evidence_fallback,
)

from backend.app.agent.llm import LanguageModelError

from backend.app.agent.workflow import ResearchAgent


def call(
    name="search_catalog",
    arguments=None,
):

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

    def chat(
        self,
        messages,
        tools=None,
    ):

        value = next(self.replies)

        if isinstance(value, Exception):
            raise value

        return value


def search_tool(name, arguments):

    return {
        "status": "ok",

        "tool": "search_catalog",

        "data": {
            "query": "machine learning",

            "publications": [
                {
                    "paper_id": 42,

                    "title": (
                        "Example learning research"
                    ),

                    "abstract": {
                        "text": (
                            "This study evaluates "
                            "a learning algorithm."
                        ),
                    },

                    "retrieval_score": 0.8,
                },
            ],
        },
    }


def test_malformed_citations():

    references = {
        "P42": {},
    }

    for answer in [
        "Example [P042].",
        "Example [p42].",
        "Example [P42, P43].",
        "Example [P 42].",
        "Example [P42",
        "Example [P42] and [P999].",
    ]:

        assert not validate_citations(
            answer,
            references,
        )["valid"]


def test_title_only_evidence_rejected():

    references = {
        "P42": {
            "evidence_types": [
                "title_only"
            ],
        },
    }

    result = assess_answer(
        "The study proves the hypothesis [P42].",
        references,
    )

    assert result["valid"] is False


def test_missing_list_item_citation():

    references = {
        "P42": {
            "evidence_types": [
                "abstract"
            ],
        },
    }

    result = assess_answer(
        "1. First study [P42].\n"
        "2. Another unsupported study.",
        references,
    )

    assert result["valid"] is False


def test_evidence_fallback_preserves_excerpt():

    result = {
        "publications": [
            {
                "paper_id": 42,
                "title": "Scientific publication",
                "evidence_type": "abstract",

                "abstract_excerpt": (
                    "Actual retrieved excerpt [P999]."
                ),
            },
        ],
    }

    references = collect_references(
        result
    )

    answer = evidence_fallback(
        references
    )

    assert (
        "Actual retrieved excerpt" in answer
    )

    assert "[P42]" in answer

    assert "[P999]" not in answer


def test_reference_merge_preserves_evidence():

    first = {
        "P42": {
            "reference": "P42",
            "paper_id": 42,
            "title": "Scientific publication",
            "evidence_types": ["abstract"],
            "abstract_excerpt": "Abstract evidence.",
        },
    }

    second = {
        "P42": {
            "reference": "P42",
            "paper_id": 42,
            "title": "Scientific publication",

            "evidence_types": [
                "licensed_article_excerpt"
            ],

            "article_excerpt": "Article evidence.",

            "article_offset": 200,
        },
    }

    combined = merge_references(
        first,
        second,
    )["P42"]

    assert combined["abstract_excerpt"]

    assert combined["article_excerpt"]

    assert combined["article_offset"] == 200

    assert set(combined["evidence_types"]) == {
        "abstract",
        "licensed_article_excerpt",
    }


def test_quick_evidence_mode():

    provider = FakeProvider([
        reply(calls=[call()]),
    ])

    result = ResearchAgent(
        search_tool,
        provider,
    ).ask(
        "Find learning publications.",
        response_mode="evidence",
    )

    assert result["status"] == "evidence_only"

    assert result["response_mode"] == "evidence"

    assert result["metrics"]["model_calls"] == 1

    assert result["metrics"]["tool_rounds"] == 1

    assert "[P42]" in result["answer"]

    assert "Abstract excerpt:" in result["answer"]


def test_model_failure_preserves_evidence():

    provider = FakeProvider([
        reply(calls=[call()]),

        LanguageModelError(
            "Simulated model timeout."
        ),
    ])

    result = ResearchAgent(
        search_tool,
        provider,
    ).ask("Find scientific publications.")

    assert result["status"] == "evidence_only"

    assert result["metrics"]["model_failures"] == 1

    assert len(result["sources"]) == 1

    assert "[P42]" in result["answer"]

    assert "Abstract excerpt:" in result["answer"]


def test_initial_model_failure():

    provider = FakeProvider([
        LanguageModelError(
            "Ollama unavailable."
        ),
    ])

    result = ResearchAgent(
        search_tool,
        provider,
    ).ask("Find research.")

    assert result["status"] == "insufficient_evidence"

    assert result["sources"] == []

    assert result["metrics"]["model_failures"] == 1


def test_profile_cannot_support_scientific_claims():

    def profile_tool(name, arguments):

        return {
            "status": "ok",

            "tool": "get_research_profile",

            "data": {
                "declared_interests": [
                    "bioinformatics"
                ],

                "history_size": 3,
            },
        }

    provider = FakeProvider([
        reply(calls=[
            call(
                "get_research_profile",
                {},
            )
        ]),

        reply(
            "Unsupported scientific conclusion."
        ),
    ])

    result = ResearchAgent(
        profile_tool,
        provider,
    ).ask("What are my research interests?")

    assert result["status"] == "evidence_only"

    assert "bioinformatics" in result["answer"]

    assert (
        "Unsupported scientific conclusion"
        not in result["answer"]
    )


def test_invalid_response_mode():

    agent = ResearchAgent(
        search_tool,
        FakeProvider([]),
    )

    with pytest.raises(ValueError):

        agent.ask(
            "Find research.",
            response_mode="invalid",
        )
