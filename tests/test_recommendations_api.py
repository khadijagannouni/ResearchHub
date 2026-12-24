"""End-to-end recommendation API integration tests."""

import json
from uuid import uuid4

import numpy as np
import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db

from ml.recommendation.engine import SUPPORTED_STRATEGIES
from ml.explainability.service import get_explainability_service


@pytest.fixture
def client():

    connection = engine.connect()
    transaction = connection.begin()

    def override_get_db():

        with Session(

            bind=connection,

            join_transaction_mode="create_savepoint",

            expire_on_commit=False

        ) as session:

            try:
                yield session

            except Exception:
                session.rollback()
                raise

    previous = app.dependency_overrides.copy()

    app.dependency_overrides[
        get_db
    ] = override_get_db

    try:

        with TestClient(app) as test_client:

            yield test_client

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            previous
        )

        transaction.rollback()
        connection.close()


def register_researcher(client, interests=None):

    response = client.post(

        "/api/auth/register",

        json={

            "email": (
                f"researcher-{uuid4().hex}@example.com"
            ),

            "full_name": "Recommendation Test Researcher",

            "password": "ResearchHub-test-password-2026"
        }
    )

    assert response.status_code == 201, response.text

    headers = {

        "Authorization": (
            f"Bearer {response.json()['access_token']}"
        )
    }

    if interests is not None:

        update_interests(
            client,
            headers,
            interests
        )

    return headers


def update_interests(client, headers, interests):

    response = client.put(

        "/api/profile/interests",

        headers=headers,

        json={

            "interests": interests,

            "skip": len(interests) == 0
        }
    )

    assert response.status_code == 200, response.text

    return response.json()


def update_library(
    client,
    headers,
    paper_id,
    **actions
):

    response = client.put(

        f"/api/library/{paper_id}",

        headers=headers,

        json=actions
    )

    assert response.status_code == 200, response.text

    return response.json()


def recommend(
    client,
    headers,
    strategy="optimized_hybrid",
    k=10
):

    response = client.get(

        "/api/recommendations",

        headers=headers,

        params={
            "strategy": strategy,
            "k": k
        }
    )

    assert response.status_code == 200, response.text

    assert response.headers[
        "cache-control"
    ] == "no-store"

    return response.json()


def paper_ids(result):

    return [
        item["paper_id"]
        for item in result["recommendations"]
    ]


def test_recommendations_require_authentication(client):

    assert client.get(
        "/api/recommendations"
    ).status_code == 401

    assert client.get(
        "/api/recommendations/strategies"
    ).status_code == 401


def test_onboarding_required(client):

    headers = register_researcher(client)

    response = client.get(

        "/api/recommendations",

        headers=headers
    )

    assert response.status_code == 409


def test_cold_start_popularity_fallback(client):

    headers = register_researcher(
        client,
        interests=[]
    )

    result = recommend(
        client,
        headers
    )

    assert result["ranking_source"] == (
        "popularity_fallback"
    )

    assert result["recommendation_count"] == 10

    assert result["personalized_count"] == 0

    assert result["fallback_count"] == 10

    for item in result["recommendations"]:

        assert item["hybrid_score"] is None

        assert item["explanation"]["available"]

        assert item["explanation"][
            "model_contributions"
        ] == []

        assert item["explanation"]["reasons"][0][
            "type"
        ] == "popularity_fallback"


def test_interest_based_recommendations(client):

    interests = [
        "machine learning",
        "neural networks"
    ]

    headers = register_researcher(
        client,
        interests=interests
    )

    result = recommend(
        client,
        headers
    )

    assert result["ranking_source"] == (
        "declared_interests"
    )

    assert result["declared_interests"] == interests

    assert result["available_models"] == ["TF-IDF"]

    assert result["effective_weights"]["TF-IDF"] == 1.0

    assert result["personalized_count"] == 10

    assert result["history_size"] == 0

    assert "user_id" not in result

    # Compare the API against the reusable ML service.
    service = get_explainability_service()

    expected = service.recommend_application_user(
        interests=interests
    )

    assert paper_ids(result) == paper_ids(expected)

    for item in result["recommendations"]:

        assert item["title"]

        assert "abstract_preview" in item

        assert item["source"] == "CiteULike-a"

        assert item["explanation"]["available"]


@pytest.mark.parametrize(
    "strategy",
    SUPPORTED_STRATEGIES
)
def test_dynamic_recommendation_strategies(
    client,
    strategy
):

    interests = [
        "protein interactions",
        "bioinformatics"
    ]

    headers = register_researcher(
        client,
        interests=interests
    )

    update_library(
        client, headers, 0,
        saved=True
    )

    update_library(
        client, headers, 4926,
        selected=True
    )

    update_library(
        client, headers, 9422,
        read=True
    )

    result = recommend(
        client,
        headers,
        strategy=strategy
    )

    assert result["strategy"] == strategy

    assert result["history_size"] == 3

    assert result["ranking_source"] == (
        "dynamic_hybrid"
    )

    assert result["recommendation_count"] == 10

    ids = paper_ids(result)

    assert len(set(ids)) == 10

    assert not set(ids).intersection(
        {0, 4926, 9422}
    )

    assert np.isclose(
        sum(result["effective_weights"].values()),
        1.0
    )

    expected = (
        get_explainability_service()
        .recommend_application_user(
            interests=interests,
            selected_paper_ids=[0, 4926, 9422],
            strategy=strategy
        )
    )

    assert ids == paper_ids(expected)

    assert [
        item["rank"]
        for item in result["recommendations"]
    ] == list(range(1, 11))

    for item in result["recommendations"]:

        assert item["explanation"]["available"]

        components = item["explanation"][
            "model_contributions"
        ]

        np.testing.assert_allclose(

            sum(
                component["weighted_contribution"]
                for component in components
            ),

            item["hybrid_score"],

            rtol=1e-6,

            atol=1e-7
        )

        if strategy != "optimized_hybrid":

            reason_types = {

                reason["type"]

                for reason in item[
                    "explanation"
                ]["reasons"]
            }

            assert strategy in reason_types

        collaborative = (

            item["explanation"]["evidence"]
            .get("collaborative") or {}
        )

        knn = collaborative.get("knn") or {}

        for support in knn.get(
            "supporting_publications", []
        ):

            count = support.get(
                "co_selection_count"
            )

            assert count is None or count >= 5

    json.dumps(
        result,
        allow_nan=False
    )


def test_interest_updates_change_recommendations(client):

    headers = register_researcher(

        client,

        interests=[
            "machine learning",
            "neural networks",
            "artificial intelligence"
        ]
    )

    first = recommend(
        client,
        headers
    )

    update_interests(

        client,

        headers,

        [
            "protein interactions",
            "molecular docking",
            "structural biology"
        ]
    )

    second = recommend(
        client,
        headers
    )

    assert paper_ids(first) != paper_ids(second)

    assert second["declared_interests"] == [

        "protein interactions",

        "molecular docking",

        "structural biology"
    ]


def test_recommendation_account_isolation(client):

    first_headers = register_researcher(
        client,
        interests=["machine learning"]
    )

    second_headers = register_researcher(
        client,
        interests=["protein interactions"]
    )

    second_before = recommend(
        client,
        second_headers
    )

    update_library(
        client,
        first_headers,
        4926,
        saved=True
    )

    first = recommend(
        client,
        first_headers
    )

    second_after = recommend(
        client,
        second_headers
    )

    assert first["history_size"] == 1

    assert second_after["history_size"] == 0

    assert paper_ids(second_before) == paper_ids(
        second_after
    )

    assert second_after["declared_interests"] == [
        "protein interactions"
    ]


def test_invalid_recommendation_parameters(client):

    headers = register_researcher(
        client,
        interests=["machine learning"]
    )

    for parameters in [

        {"k": 0},

        {"k": -1},

        {"k": 101},

        {"k": "abc"},

        {"strategy": "unknown"}
    ]:

        response = client.get(

            "/api/recommendations",

            headers=headers,

            params=parameters
        )

        assert response.status_code == 422

    result = recommend(
        client,
        headers,
        k=5
    )

    assert result["recommendation_count"] == 5
    assert result["requested_k"] == 5

    strategies = client.get(

        "/api/recommendations/strategies",

        headers=headers
    )

    assert strategies.status_code == 200

    assert {

        item["id"]

        for item in strategies.json()

    } == set(SUPPORTED_STRATEGIES)


def test_views_are_not_positive_signals(client):

    headers = register_researcher(
        client,
        interests=[]
    )

    response = client.post(

        "/api/library/4926/view",

        headers=headers
    )

    assert response.status_code == 204

    result = recommend(
        client,
        headers
    )

    assert result["history_size"] == 0

    assert result["ranking_source"] == (
        "popularity_fallback"
    )


def test_removing_activity_updates_profile(client):

    headers = register_researcher(
        client,
        interests=[]
    )

    update_library(

        client,

        headers,

        4926,

        saved=True,

        selected=True,

        read=True
    )

    first = recommend(
        client,
        headers
    )

    assert first["history_size"] == 1

    assert first["ranking_source"] == "dynamic_hybrid"

    update_library(

        client,

        headers,

        4926,

        saved=False,

        selected=False,

        read=False
    )

    second = recommend(
        client,
        headers
    )

    assert second["history_size"] == 0

    assert second["ranking_source"] == (
        "popularity_fallback"
    )


def test_unavailable_artifacts(client, monkeypatch):

    from backend.app import recommendations

    headers = register_researcher(
        client,
        interests=["machine learning"]
    )

    def unavailable():

        raise FileNotFoundError(
            "Test missing artifact"
        )

    monkeypatch.setattr(

        recommendations,

        "get_explainability_service",

        unavailable
    )

    response = client.get(

        "/api/recommendations",

        headers=headers
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "Recommendation service is unavailable"
    )
