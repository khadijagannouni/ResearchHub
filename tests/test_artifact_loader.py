
"""Integration tests for the ResearchHub artifact loader."""

import numpy as np
import pytest

from scipy import sparse

from ml.artifact_loader import (
    MLArtifacts,
    get_artifacts,
    load_artifacts,
    validate_artifacts
)


@pytest.fixture(scope="module")
def artifacts():
    return get_artifacts()


def test_artifact_container(artifacts):

    assert isinstance(artifacts, MLArtifacts)


def test_dataset_dimensions(artifacts):

    assert artifacts.n_users == 5551
    assert artifacts.n_papers == 16980
    assert artifacts.train_matrix.nnz == 168332


def test_publication_alignment(artifacts):

    np.testing.assert_array_equal(

        artifacts.papers["paper_id"].to_numpy(),

        np.arange(artifacts.n_papers)
    )


def test_sparse_matrix_preservation(artifacts):

    matrices = [

        artifacts.train_matrix,

        artifacts.tfidf_matrix,

        artifacts.user_profiles,

        artifacts.item_knn_matrix
    ]

    for matrix in matrices:

        assert sparse.isspmatrix_csr(matrix)


def test_tfidf_dimensions(artifacts):

    assert artifacts.tfidf_matrix.shape == (
        16980, 50000
    )

    assert artifacts.user_profiles.shape == (
        5551, 50000
    )


def test_knn_dimensions(artifacts):

    assert artifacts.item_knn_matrix.shape == (
        16980, 16980
    )


def test_als_dimensions(artifacts):

    assert artifacts.als_user_factors.shape == (
        5551, 64
    )

    assert artifacts.als_item_factors.shape == (
        16980, 64
    )


def test_scibert_dimensions(artifacts):

    assert artifacts.scibert_embeddings.shape == (
        16980, 768
    )

    assert artifacts.semantic_user_profiles.shape == (
        5551, 768
    )


def test_hybrid_weights(artifacts):

    expected_weights = {

        "TF-IDF": 0.15,

        "KNN": 0.35,

        "ALS": 0.45,

        "SciBERT": 0.05
    }

    assert artifacts.hybrid_weights == expected_weights

    assert np.isclose(
        sum(artifacts.hybrid_weights.values()),
        1.0
    )


def test_cold_item_identification(artifacts):

    assert artifacts.warm_items.sum() == 16948

    assert len(artifacts.cold_paper_ids) == 32

    assert np.all(
        artifacts.popularity_scores[
            artifacts.cold_paper_ids
        ] == 0
    )


def test_advanced_features(artifacts):

    assert artifacts.paper_novelty_scores.shape == (
        artifacts.n_papers,
    )

    assert artifacts.paper_topic_popularity.shape == (
        artifacts.n_papers,
    )

    assert np.isfinite(
        artifacts.paper_novelty_scores
    ).all()

    assert np.all(
        (artifacts.paper_topic_popularity >= 0)
        & (artifacts.paper_topic_popularity <= 1)
    )


def test_advanced_parameters(artifacts):

    config = artifacts.advanced_config

    assert config["diversity"]["lambda"] == 0.4

    assert config["discovery"]["beta"] == 0.2

    assert config["topic_popularity"]["gamma"] == 0.1


def test_taxonomy_coverage(artifacts):

    classified_papers = (
        artifacts.paper_taxonomy["paper_id"].nunique()
    )

    assert classified_papers == 9782


def test_explainability_configuration(artifacts):

    config = artifacts.explainability_config

    assert config["schema_version"] == "1.0"

    assert config["explanation_type"] == "rule_based"

    assert config["requires_llm"] is False


def test_artifact_cache(artifacts):

    second_reference = get_artifacts()

    assert artifacts is second_reference


def test_missing_artifacts(tmp_path):

    with pytest.raises(
        FileNotFoundError,
        match="Required ResearchHub artifacts are missing"
    ):

        load_artifacts(project_root=tmp_path)


def test_complete_artifact_validation(artifacts):

    validate_artifacts(artifacts)
