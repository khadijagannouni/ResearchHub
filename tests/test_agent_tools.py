"""Tests for the read-only agent research tools."""

from datetime import datetime, timezone
from uuid import uuid4

import json

import pytest

from sqlalchemy.orm import Session

from backend.app.database import engine

from backend.app.models import (
    User,
    UserInterest,
    LibraryEntry,
)

from backend.app.agent.tools import (
    ResearchTools,
    get_tool_definitions,
)

from backend.app import publication_access


@pytest.fixture
def research_tools():

    connection = engine.connect()

    transaction = connection.begin()

    db = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    try:

        user = User(
            email=f"agent-{uuid4().hex}@example.com",
            full_name="Agent Test Researcher",
            password_hash="test-only-not-a-valid-password",
        )

        other_user = User(
            email=f"agent-{uuid4().hex}@example.com",
            full_name="Other Test Researcher",
            password_hash="test-only-not-a-valid-password",
        )

        db.add_all([
            user,
            other_user,
        ])

        db.flush()

        db.add_all([

            UserInterest(
                user_id=user.id,
                interest="machine learning",
                normalized_interest="machine learning",
            ),

            UserInterest(
                user_id=other_user.id,
                interest="marine ecology",
                normalized_interest="marine ecology",
            ),

            LibraryEntry(
                user_id=user.id,
                publication_id=0,
                saved_at=datetime.now(
                    timezone.utc
                ),
            ),

            LibraryEntry(
                user_id=other_user.id,
                publication_id=1,
                saved_at=datetime.now(
                    timezone.utc
                ),
            ),
        ])

        db.flush()

        yield ResearchTools(
            db,
            user.id,
        )

    finally:

        db.close()

        if transaction.is_active:
            transaction.rollback()

        connection.close()


def test_tool_definitions():

    definitions = get_tool_definitions()

    assert len(definitions) == 6

    for definition in definitions:

        properties = (
            definition["parameters"]["properties"]
        )

        assert "user_id" not in properties

        assert (
            definition["parameters"]
            ["additionalProperties"] is False
        )


def test_unknown_tool(research_tools):

    result = research_tools.run(
        "delete_publication",
        {"paper_id": 0},
    )

    assert result["status"] == "error"


def test_invalid_arguments(research_tools):

    invalid_requests = [

        (
            "search_catalog",
            {"query": "", "limit": 5},
        ),

        (
            "search_catalog",
            {
                "query": "science",
                "limit": 100,
            },
        ),

        (
            "get_publication",
            {"paper_id": -1},
        ),

        (
            "get_publication",
            {"paper_id": "0"},
        ),

        (
            "recommend_publications",
            {"strategy": "invalid"},
        ),
    ]

    for name, arguments in invalid_requests:

        result = research_tools.run(
            name,
            arguments,
        )

        assert result["status"] == "error"


def test_search_catalog(research_tools):

    result = research_tools.run(
        "search_catalog",
        {
            "query": "machine learning",
            "limit": 5,
        },
    )

    assert result["status"] == "ok"

    papers = result["data"]["publications"]

    assert len(papers) == 5

    assert len({
        paper["paper_id"]
        for paper in papers
    }) == 5

    scores = [
        paper["retrieval_score"]
        for paper in papers
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )

    assert all(
        score > 0
        for score in scores
    )

    assert all(
        paper["evidence_type"] == "abstract"
        for paper in papers
    )

    json.dumps(
        result,
        allow_nan=False,
    )


def test_publication_details(research_tools):

    result = research_tools.run(
        "get_publication",
        {"paper_id": 0},
    )

    assert result["status"] == "ok"

    paper = result["data"]

    assert paper["paper_id"] == 0
    assert paper["reference"] == "P0"
    assert paper["title"]
    assert paper["evidence_type"] == "abstract"

    assert len(
        paper["abstract"]["text"]
    ) <= 6000


def test_missing_publication(research_tools):

    result = research_tools.run(
        "get_publication",
        {"paper_id": 2147483647},
    )

    assert result["status"] == "error"


def test_profile_account_isolation(research_tools):

    result = research_tools.run(
        "get_research_profile",
        {},
    )

    assert result["status"] == "ok"

    assert (
        result["data"]["declared_interests"]
        == ["machine learning"]
    )

    assert result["data"]["history_size"] == 1

    assert "marine ecology" not in json.dumps(
        result
    )


def test_account_override_rejected(research_tools):

    result = research_tools.run(
        "get_research_profile",
        {"user_id": str(uuid4())},
    )

    assert result["status"] == "error"


def test_personalized_recommendations(research_tools):

    result = research_tools.run(
        "recommend_publications",
        {
            "strategy": "optimized_hybrid",
            "limit": 5,
        },
    )

    assert result["status"] == "ok"

    papers = result["data"]["recommendations"]

    assert len(papers) == 5

    ids = [
        paper["paper_id"]
        for paper in papers
    ]

    assert 0 not in ids

    assert len(set(ids)) == 5

    assert all(
        paper["recommendation_evidence"]["summary"]
        for paper in papers
    )

    json.dumps(
        result,
        allow_nan=False,
    )


def test_recommendation_explanation(research_tools):

    result = research_tools.run(
        "recommend_publications",
        {"limit": 5},
    )

    first = result["data"]["recommendations"][0]

    explanation = research_tools.run(
        "explain_recommendation",
        {"paper_id": first["paper_id"]},
    )

    assert explanation["status"] == "ok"

    evidence = explanation["data"]

    assert evidence["status"] == "available"

    assert (
        evidence["paper_id"]
        == first["paper_id"]
    )

    assert evidence["evidence"]["summary"]


def test_licensed_article_evidence(
    research_tools,
    monkeypatch,
):

    monkeypatch.setattr(
        publication_access,
        "get_metadata",
        lambda title: {
            "title": title,
        },
    )

    monkeypatch.setattr(
        publication_access,
        "retrieve_article_text",
        lambda metadata: {
            "status": "available",
            "title": metadata["title"],
            "source_url": "https://example.org/article",
            "license_url": (
                "https://creativecommons.org/"
                "licenses/by/4.0/"
            ),
            "attribution": "Synthetic test article",
            "blocks": [
                {
                    "kind": "heading",
                    "text": "Methods",
                },
                {
                    "kind": "paragraph",
                    "text": "Evidence paragraph. " * 1000,
                },
            ],
        },
    )

    result = research_tools.run(
        "get_full_text",
        {"paper_id": 0},
    )

    assert result["status"] == "ok"

    article = result["data"]

    assert article["status"] == "available"

    assert (
        article["evidence_type"]
        == "licensed_article_text"
    )

    assert "Methods" in article["text"]

    assert len(article["text"]) <= 12000

    assert article["next_offset"] == 12000

    following = research_tools.run(
        "get_full_text",
        {
            "paper_id": 0,
            "offset": article["next_offset"],
        },
    )

    assert (
        following["data"]["offset"]
        == 12000
    )


def test_unavailable_full_text(
    research_tools,
    monkeypatch,
):

    monkeypatch.setattr(
        publication_access,
        "get_metadata",
        lambda title: {},
    )

    monkeypatch.setattr(
        publication_access,
        "retrieve_article_text",
        lambda metadata: {
            "status": "unavailable",
            "reason": "No supported license.",
        },
    )

    result = research_tools.run(
        "get_full_text",
        {"paper_id": 0},
    )

    assert result["status"] == "ok"

    assert (
        result["data"]["status"]
        == "unavailable"
    )

    assert "text" not in result["data"]
