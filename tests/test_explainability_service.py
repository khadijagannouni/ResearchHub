"""Integration tests for evidence-based explanations."""

import json

import numpy as np
import pytest

from ml.recommendation.engine import SUPPORTED_STRATEGIES
from ml.explainability.service import get_explainability_service


@pytest.fixture(scope="module")
def service():
    return get_explainability_service()


@pytest.mark.parametrize("strategy", SUPPORTED_STRATEGIES)
def test_benchmark_explanations(service, strategy):

    original = service.engine.recommend_existing_user(
        user_id=0,
        strategy=strategy
    )

    explained = service.recommend_existing(
        user_id=0,
        strategy=strategy
    )

    assert [
        item["paper_id"]
        for item in explained["recommendations"]
    ] == [
        item["paper_id"]
        for item in original["recommendations"]
    ]

    for item in explained["recommendations"]:

        explanation = item["explanation"]
        assert explanation["available"]

        components = explanation["model_contributions"]

        np.testing.assert_allclose(
            sum(
                model["weighted_contribution"]
                for model in components
            ),
            item["hybrid_score"],
            rtol=1e-6,
            atol=1e-7
        )

        assert np.isclose(
            sum(
                model["contribution_percentage"]
                for model in components
            ),
            100.0
        )

    json.dumps(explained, allow_nan=False)


@pytest.mark.parametrize("strategy", SUPPORTED_STRATEGIES)
def test_dynamic_explanations(service, strategy):

    arguments = {
        "interests": ["protein interactions"],
        "selected_paper_ids": [4926, 9422],
        "strategy": strategy
    }

    original = service.dynamic_engine.recommend(**arguments)

    explained = service.recommend_application_user(**arguments)

    assert [
        item["paper_id"]
        for item in explained["recommendations"]
    ] == [
        item["paper_id"]
        for item in original["recommendations"]
    ]

    assert "user_id" not in explained

    for item in explained["recommendations"]:

        assert item["paper_id"] not in [4926, 9422]

        explanation = item["explanation"]

        assert explanation["available"]
        assert explanation["reasons"]

        for model in explanation["model_contributions"]:

            assert model["effective_weight"] == (
                explained["effective_weights"][model["model"]]
            )

        if strategy != "optimized_hybrid":

            reason_types = {
                reason["type"]
                for reason in explanation["reasons"]
            }

            assert strategy in reason_types

    json.dumps(explained, allow_nan=False)


@pytest.mark.parametrize(
    "interests",
    [[], ["zzzxxyyunrecognizedresearchterm"]]
)
def test_fallback_explanations(service, interests):

    response = service.recommend_application_user(
        interests=interests
    )

    assert response["fallback_count"] == 10

    for item in response["recommendations"]:

        assert item["hybrid_score"] is None
        assert item["dominant_model"] is None

        explanation = item["explanation"]

        assert explanation["available"]
        assert explanation["model_contributions"] == []

        assert explanation["reasons"][0]["type"] == (
            "popularity_fallback"
        )

        assert explanation["evidence"][
            "training_selection_count"
        ] == service.artifacts.popularity_scores[
            item["paper_id"]
        ]


def test_interest_only_explanations(service):

    response = service.recommend_application_user(
        interests=["machine learning", "neural networks"]
    )

    assert response["effective_weights"]["TF-IDF"] == 1.0

    for item in response["recommendations"]:

        explanation = item["explanation"]

        reason_types = {
            reason["type"]
            for reason in explanation["reasons"]
        }

        assert reason_types == {"content_similarity"}

        assert explanation["evidence"]["collaborative"] is None
        assert explanation["evidence"]["semantic"] is None

        keywords = explanation["evidence"]["content"]["keywords"]

        assert keywords

        assert all(
            keyword["from_declared_interests"]
            for keyword in keywords
        )


def test_cold_item_explanation(service):

    context = service.dynamic_engine.score_profile(
        selected_paper_ids=[4926, 9422]
    )

    paper_id = int(service.artifacts.cold_paper_ids[0])

    record = {
        "paper_id": paper_id,
        "rank": 1,
        "strategy": "optimized_hybrid",
        "ranking_source": "dynamic_hybrid",
        "hybrid_score": float(
            context["hybrid_scores"][paper_id]
        )
    }

    explained = service.explain_record(record, context)

    reason_types = {
        item["type"]
        for item in explained["explanation"]["reasons"]
    }

    assert "knn_collaborative" not in reason_types
    assert "als_collaborative" not in reason_types


def test_profile_is_scored_only_once(service, monkeypatch):

    original = service.dynamic_engine.score_profile
    call_count = 0

    def counted_score(*args, **kwargs):

        nonlocal call_count
        call_count += 1

        return original(*args, **kwargs)

    monkeypatch.setattr(
        service.dynamic_engine,
        "score_profile",
        counted_score
    )

    response = service.recommend_application_user(
        interests=["machine learning"]
    )

    assert response["recommendation_count"] == 10
    assert call_count == 1
