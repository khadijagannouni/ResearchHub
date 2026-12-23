
"""Regression tests for the recommendation engine."""

import json

import numpy as np
import pytest

from ml.artifact_loader import PROJECT_ROOT

from ml.recommendation.engine import (
    SUPPORTED_STRATEGIES,
    get_recommendation_engine
)


@pytest.fixture(scope="module")
def engine():

    return get_recommendation_engine()


REFERENCE_FILES = {

    "optimized_hybrid":
        "hybrid_explanation_example.json",

    "diversity":
        "diversity_explanation_example.json",

    "discovery":
        "discovery_explanation_example.json",

    "topic_popularity":
        "topic_popularity_explanation_example.json"
}


@pytest.mark.parametrize(
    "strategy",
    SUPPORTED_STRATEGIES
)
def test_matches_notebook_rankings(
    engine,
    strategy
):

    path = (
        PROJECT_ROOT
        / "artifacts"
        / "explainability"
        / REFERENCE_FILES[strategy]
    )

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        expected = json.load(file)

    actual = engine.recommend_existing_user(
        user_id=0,
        strategy=strategy,
        k=10
    )

    expected_items = expected["recommendations"]

    actual_items = actual["recommendations"]

    # Verify exact ranking consistency.
    assert [

        item["paper_id"]
        for item in actual_items

    ] == [

        item["paper_id"]
        for item in expected_items
    ]

    # Verify hybrid score consistency.
    np.testing.assert_allclose(

        [
            item["hybrid_score"]
            for item in actual_items
        ],

        [
            item["hybrid_score"]
            for item in expected_items
        ],

        rtol=1e-6,
        atol=1e-7
    )

    # Verify advanced strategy ranking scores.
    np.testing.assert_allclose(

        [
            item["ranking_score"]
            for item in actual_items
        ],

        [
            item["ranking_score"]
            for item in expected_items
        ],

        rtol=1e-6,
        atol=1e-7
    )


@pytest.mark.parametrize(
    "strategy",
    SUPPORTED_STRATEGIES
)
def test_recommendation_integrity(
    engine,
    strategy
):

    # Test multiple researchers.
    for user_id in [0, 100, 1000, 3000, 5550]:

        result = engine.recommend_existing_user(
            user_id=user_id,
            strategy=strategy,
            k=10
        )

        recommendations = result["recommendations"]

        ids = [
            item["paper_id"]
            for item in recommendations
        ]

        seen_ids = engine.artifacts.train_matrix[
            user_id
        ].indices

        assert len(ids) == 10

        assert len(set(ids)) == 10

        assert not np.isin(
            ids,
            seen_ids
        ).any()

        assert all(
            0 <= paper_id < engine.n_papers
            for paper_id in ids
        )

        assert [
            item["rank"]
            for item in recommendations
        ] == list(range(1, 11))

        # Check strict JSON compatibility.
        json.dumps(
            result,
            allow_nan=False
        )


def test_hybrid_score_reconstruction(engine):

    context = engine.score_existing_user(0)

    eligible = context["candidate_mask"]

    reconstructed = np.sum(

        list(
            context["contributions"].values()
        ),

        axis=0
    )

    np.testing.assert_allclose(

        reconstructed[eligible],

        context["hybrid_scores"][eligible],

        rtol=1e-6,

        atol=1e-7
    )

    assert np.isneginf(

        context["hybrid_scores"][~eligible]

    ).all()


def test_cold_items_have_no_collaborative_score(
    engine
):

    context = engine.score_existing_user(0)

    cold_ids = engine.artifacts.cold_paper_ids

    for model in ("KNN", "ALS"):

        assert np.all(

            context["normalized_scores"][model][
                cold_ids
            ] == 0
        )

        assert np.all(

            context["contributions"][model][
                cold_ids
            ] == 0
        )


@pytest.mark.parametrize(
    "strategy",
    SUPPORTED_STRATEGIES
)
def test_deterministic_recommendations(
    engine,
    strategy
):

    first = engine.recommend_existing_user(
        user_id=0,
        strategy=strategy
    )

    second = engine.recommend_existing_user(
        user_id=0,
        strategy=strategy
    )

    assert (

        first["recommendations"]

        == second["recommendations"]
    )


@pytest.mark.parametrize(

    "user_id,strategy,k",

    [

        (-1, "optimized_hybrid", 10),

        (5551, "optimized_hybrid", 10),

        (0, "unknown_strategy", 10),

        (0, "optimized_hybrid", 0),

        (0, "optimized_hybrid", 101)
    ]
)
def test_invalid_requests(
    engine,
    user_id,
    strategy,
    k
):

    with pytest.raises(ValueError):

        engine.recommend_existing_user(
            user_id=user_id,
            strategy=strategy,
            k=k
        )
