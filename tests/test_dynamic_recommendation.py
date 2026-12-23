
"""Tests for dynamic application-user personalization."""

import json

import numpy as np
import pytest

from sklearn.preprocessing import normalize

from ml.recommendation.engine import SUPPORTED_STRATEGIES

from ml.recommendation.dynamic import get_dynamic_engine


@pytest.fixture(scope="module")
def engine():

    return get_dynamic_engine()


def test_empty_profile_fallback(engine):

    response = engine.recommend(k=10)

    assert response["ranking_source"] == (
        "popularity_fallback"
    )

    assert response["personalized_count"] == 0
    assert response["fallback_count"] == 10

    assert len(response["available_models"]) == 0

    popularity = engine.artifacts.popularity_scores

    ids = np.arange(engine.n_papers)

    expected = ids[
        np.lexsort((ids, -popularity))[:10]
    ]

    actual = [
        item["paper_id"]
        for item in response["recommendations"]
    ]

    np.testing.assert_array_equal(
        actual,
        expected
    )


def test_declared_interest_personalization(engine):

    response = engine.recommend(

        interests=[
            "machine learning",
            "neural networks"
        ]
    )

    assert response["ranking_source"] == (
        "declared_interests"
    )

    assert response["available_models"] == ["TF-IDF"]

    assert response["effective_weights"]["TF-IDF"] == 1.0

    assert response["personalized_count"] == 10

    for model in ("KNN", "ALS", "SciBERT"):

        assert response["effective_weights"][model] == 0


def test_different_interests_change_recommendations(engine):

    ai = engine.recommend(

        interests=[
            "machine learning",
            "neural networks",
            "artificial intelligence"
        ]
    )

    biology = engine.recommend(

        interests=[
            "protein interactions",
            "molecular docking",
            "structural biology"
        ]
    )

    ai_ids = {

        item["paper_id"]

        for item in ai["recommendations"]
    }

    biology_ids = {

        item["paper_id"]

        for item in biology["recommendations"]
    }

    assert ai_ids != biology_ids


def test_independent_interest_vectorization(engine):

    interests = [
        "machine learning",
        "computer vision"
    ]

    profile = engine.build_interest_profile(
        interests
    )

    vectors = (
        engine.artifacts.tfidf_vectorizer.transform(
            interests
        )
    )

    expected = normalize(

        np.asarray(vectors.mean(axis=0)),

        norm="l2"
    )

    np.testing.assert_allclose(

        profile.toarray(),

        expected,

        rtol=1e-6,

        atol=1e-7
    )


def test_unsupported_vocabulary_fallback(engine):

    response = engine.recommend(

        interests=[
            "zzzxxyyunrecognizedresearchterm"
        ]
    )

    assert response["ranking_source"] == (
        "popularity_fallback"
    )

    assert response["fallback_count"] == 10


def test_history_based_personalization(engine):

    response = engine.recommend(

        selected_paper_ids=[0, 4926]
    )

    assert response["ranking_source"] == (
        "dynamic_hybrid"
    )

    assert response["history_size"] == 2

    assert "TF-IDF" in response["available_models"]

    assert "ALS" in response["available_models"]

    assert "SciBERT" in response["available_models"]

    assert np.isclose(

        sum(response["effective_weights"].values()),

        1.0
    )


def test_combined_profile(engine):

    profile = engine.build_profile(

        interests=["machine learning"],

        selected_paper_ids=[4926, 9422]
    )

    assert profile["interest_profile"].nnz > 0

    assert profile["history_profile"].nnz > 0

    assert profile["lexical_profile"].nnz > 0

    assert np.isclose(

        np.linalg.norm(
            profile["lexical_profile"].toarray()
        ),

        1.0
    )


def test_profile_changes_with_new_selections(engine):

    first = engine.build_profile(

        selected_paper_ids=[0]
    )

    second = engine.build_profile(

        selected_paper_ids=[0, 4926]
    )

    assert not np.allclose(

        first["lexical_profile"].toarray(),

        second["lexical_profile"].toarray()
    )

    assert not np.allclose(

        first["semantic_profile"],

        second["semantic_profile"]
    )


def test_als_fold_in(engine):

    history = engine.validate_history(
        [4926, 9422]
    )

    factors = engine.fold_in_als(history)

    assert factors.shape == (64,)

    assert np.isfinite(factors).all()

    assert np.linalg.norm(factors) > 0


def test_cold_item_collaborative_protection(engine):

    context = engine.score_profile(

        selected_paper_ids=[4926, 9422]
    )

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


def test_cold_history_does_not_create_als_evidence(engine):

    cold_id = int(
        engine.artifacts.cold_paper_ids[0]
    )

    context = engine.score_profile(

        selected_paper_ids=[cold_id]
    )

    assert np.all(

        context["profile"]["als_profile"] == 0
    )

    assert context["effective_weights"]["ALS"] == 0


def test_dynamic_score_reconstruction(engine):

    context = engine.score_profile(

        interests=["protein interactions"],

        selected_paper_ids=[4926, 9422]
    )

    reconstructed = np.sum(

        list(context["contributions"].values()),

        axis=0
    )

    eligible = context["candidate_mask"]

    np.testing.assert_allclose(

        reconstructed[eligible],

        context["hybrid_scores"][eligible],

        rtol=1e-6,

        atol=1e-7
    )

    assert np.isneginf(

        context["hybrid_scores"][~eligible]

    ).all()


@pytest.mark.parametrize(
    "strategy",
    SUPPORTED_STRATEGIES
)
def test_all_dynamic_strategies(engine, strategy):

    history = [0, 4926, 9422]

    response = engine.recommend(

        interests=["bioinformatics"],

        selected_paper_ids=history,

        strategy=strategy,

        k=10
    )

    assert response["strategy"] == strategy

    results = response["recommendations"]

    ids = [
        item["paper_id"]
        for item in results
    ]

    assert len(ids) == 10

    assert len(set(ids)) == 10

    assert not set(ids).intersection(history)

    assert [
        item["rank"]
        for item in results
    ] == list(range(1, 11))

    assert all(

        np.isfinite(item["ranking_score"])

        for item in results
    )

    json.dumps(
        response,
        allow_nan=False
    )


def test_duplicate_profile_inputs(engine):

    profile = engine.build_profile(

        interests=[
            "Machine Learning",
            "machine learning",
            "   "
        ],

        selected_paper_ids=[0, 0, 4926]
    )

    assert profile["interests"] == [
        "Machine Learning"
    ]

    assert profile["history_ids"].tolist() == [
        0, 4926
    ]


def test_no_dataset_identity_assignment(engine):

    response = engine.recommend(

        interests=["artificial intelligence"]
    )

    assert response["user_type"] == "application_user"

    assert "user_id" not in response


def test_fallback_has_no_fabricated_hybrid_score(engine):

    response = engine.recommend(

        strategy="discovery"
    )

    assert response["strategy"] == "popularity_fallback"

    for item in response["recommendations"]:

        assert item["hybrid_score"] is None

        assert item["ranking_source"] == (
            "popularity_fallback"
        )

        assert item["strategy"] == "popularity_fallback"


def test_dynamic_determinism(engine):

    arguments = {

        "interests": ["protein interactions"],

        "selected_paper_ids": [4926, 9422],

        "strategy": "diversity"
    }

    first = engine.recommend(**arguments)

    second = engine.recommend(**arguments)

    assert (

        first["recommendations"]

        == second["recommendations"]
    )


@pytest.mark.parametrize(

    "arguments",

    [

        {"selected_paper_ids": [-1]},

        {"selected_paper_ids": [16980]},

        {"selected_paper_ids": [True]},

        {"interests": [123]},

        {"interests": "machine learning"},

        {"strategy": "unknown"},

        {"k": 0},

        {"k": 101}
    ]
)
def test_invalid_dynamic_requests(engine, arguments):

    with pytest.raises(ValueError):

        engine.recommend(**arguments)
