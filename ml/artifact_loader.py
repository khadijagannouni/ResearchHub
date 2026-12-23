
"""Load and validate trained ResearchHub ML artifacts."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import json

import joblib
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class MLArtifacts:
    """Container for the shared recommendation artifacts."""

    papers: pd.DataFrame

    train_matrix: sparse.csr_matrix

    tfidf_vectorizer: TfidfVectorizer
    tfidf_matrix: sparse.csr_matrix
    user_profiles: sparse.csr_matrix

    item_knn_matrix: sparse.csr_matrix

    als_user_factors: np.ndarray
    als_item_factors: np.ndarray

    scibert_embeddings: np.ndarray
    semantic_user_profiles: np.ndarray

    popularity_scores: np.ndarray

    paper_novelty_scores: np.ndarray
    paper_topic_popularity: np.ndarray

    paper_taxonomy: pd.DataFrame
    research_taxonomy: dict
    research_topic_popularity: pd.DataFrame

    hybrid_config: dict
    advanced_config: dict
    scibert_config: dict
    explainability_config: dict

    loading_time_seconds: float

    @property
    def n_users(self) -> int:
        return self.train_matrix.shape[0]

    @property
    def n_papers(self) -> int:
        return self.train_matrix.shape[1]

    @property
    def warm_items(self) -> np.ndarray:
        return self.popularity_scores > 0

    @property
    def cold_paper_ids(self) -> np.ndarray:
        return np.flatnonzero(~self.warm_items)

    @property
    def hybrid_weights(self) -> dict:
        return {
            model: float(weight)
            for model, weight in
            self.hybrid_config["weights"].items()
        }


def load_json(path: Path) -> dict:
    """Load a JSON configuration file."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_artifacts(artifacts: MLArtifacts) -> None:
    """Verify model and dataset compatibility."""

    n_users = artifacts.n_users
    n_papers = artifacts.n_papers

    def require(condition, message):
        if not condition:
            raise ValueError(
                f"Artifact validation failed: {message}"
            )

    # Publication identifiers must match matrix rows.
    require(
        len(artifacts.papers) == n_papers,
        "Publication count mismatch"
    )

    require(
        np.array_equal(
            artifacts.papers["paper_id"].to_numpy(),
            np.arange(n_papers)
        ),
        "Publication identifiers are not aligned"
    )

    # Validate sparse matrix dimensions.
    n_features = artifacts.tfidf_matrix.shape[1]

    require(
        artifacts.tfidf_matrix.shape[0] == n_papers,
        "TF-IDF publication matrix mismatch"
    )

    require(
        artifacts.user_profiles.shape
        == (n_users, n_features),
        "TF-IDF user profile mismatch"
    )

    require(
        len(artifacts.tfidf_vectorizer.vocabulary_)
        == n_features,
        "TF-IDF vocabulary mismatch"
    )

    require(
        artifacts.item_knn_matrix.shape
        == (n_papers, n_papers),
        "KNN similarity matrix mismatch"
    )

    # Validate ALS factors.
    n_factors = artifacts.als_user_factors.shape[1]

    require(
        artifacts.als_user_factors.shape[0] == n_users,
        "ALS user factors mismatch"
    )

    require(
        artifacts.als_item_factors.shape
        == (n_papers, n_factors),
        "ALS publication factors mismatch"
    )

    # Validate semantic representations.
    embedding_size = artifacts.scibert_embeddings.shape[1]

    require(
        artifacts.scibert_embeddings.shape[0] == n_papers,
        "SciBERT publication embedding mismatch"
    )

    require(
        artifacts.semantic_user_profiles.shape
        == (n_users, embedding_size),
        "SciBERT user profile mismatch"
    )

    # Validate publication-level features.
    for name, values in {
        "Popularity": artifacts.popularity_scores,
        "Novelty": artifacts.paper_novelty_scores,
        "Topic popularity": artifacts.paper_topic_popularity
    }.items():

        require(
            values.shape == (n_papers,),
            f"{name} feature dimensions mismatch"
        )

    training_counts = np.asarray(
        artifacts.train_matrix.sum(axis=0)
    ).ravel()

    require(
        np.array_equal(
            artifacts.popularity_scores,
            training_counts
        ),
        "Popularity scores do not match training interactions"
    )

    require(
        np.all(
            (artifacts.paper_topic_popularity >= 0)
            & (artifacts.paper_topic_popularity <= 1)
        ),
        "Topic popularity scores are outside [0, 1]"
    )

    # Validate numerical values.
    sparse_matrices = {
        "Training interactions": artifacts.train_matrix,
        "TF-IDF publications": artifacts.tfidf_matrix,
        "TF-IDF user profiles": artifacts.user_profiles,
        "KNN similarities": artifacts.item_knn_matrix
    }

    for name, matrix in sparse_matrices.items():

        require(
            sparse.isspmatrix_csr(matrix),
            f"{name} must remain a CSR sparse matrix"
        )

        require(
            np.isfinite(matrix.data).all(),
            f"{name} contains non-finite values"
        )

    dense_arrays = {
        "ALS user factors": artifacts.als_user_factors,
        "ALS item factors": artifacts.als_item_factors,
        "SciBERT embeddings": artifacts.scibert_embeddings,
        "Semantic user profiles": artifacts.semantic_user_profiles,
        "Popularity scores": artifacts.popularity_scores,
        "Novelty scores": artifacts.paper_novelty_scores,
        "Topic popularity": artifacts.paper_topic_popularity
    }

    for name, values in dense_arrays.items():

        require(
            np.isfinite(values).all(),
            f"{name} contains non-finite values"
        )

    # Validate the optimized hybrid configuration.
    weights = artifacts.hybrid_weights

    require(
        set(weights) == {"TF-IDF", "KNN", "ALS", "SciBERT"},
        "Unexpected hybrid model components"
    )

    require(
        all(
            np.isfinite(weight) and weight >= 0
            for weight in weights.values()
        ),
        "Invalid hybrid model weights"
    )

    require(
        np.isclose(sum(weights.values()), 1.0),
        "Hybrid weights must sum to one"
    )

    # Validate taxonomy identifiers.
    taxonomy_ids = artifacts.paper_taxonomy["paper_id"]

    require(
        taxonomy_ids.between(0, n_papers - 1).all(),
        "Invalid taxonomy publication identifiers"
    )

    # Validate advanced recommendation parameters.
    config = artifacts.advanced_config

    parameters = {
        "Diversity lambda": config["diversity"]["lambda"],
        "Discovery beta": config["discovery"]["beta"],
        "Topic popularity gamma": config["topic_popularity"]["gamma"]
    }

    for name, value in parameters.items():

        require(
            0 <= float(value) <= 1,
            f"Invalid {name}"
        )


def load_artifacts(
    project_root: Path = PROJECT_ROOT
) -> MLArtifacts:
    """Load trained artifacts from a ResearchHub project."""

    start = perf_counter()

    project_root = Path(project_root).resolve()

    required_files = {
        "papers": "data/processed/papers.csv",
        "train_matrix": "data/splits/train_matrix.npz",

        "tfidf_vectorizer":
            "artifacts/models/tfidf_vectorizer.joblib",

        "tfidf_matrix":
            "artifacts/matrices/tfidf_matrix.npz",

        "user_profiles":
            "artifacts/matrices/user_profiles.npz",

        "item_knn_matrix":
            "artifacts/matrices/item_knn_matrix.npz",

        "als_factors":
            "artifacts/models/als_factors.npz",

        "scibert_embeddings":
            "artifacts/embeddings/scibert_embeddings.npy",

        "semantic_user_profiles":
            "artifacts/embeddings/scibert_user_profiles.npy",

        "popularity_scores":
            "artifacts/models/popularity_scores.npy",

        "paper_novelty_scores":
            "artifacts/features/paper_novelty_scores.npy",

        "paper_topic_popularity":
            "artifacts/features/paper_topic_popularity.npy",

        "paper_taxonomy":
            "artifacts/taxonomy/paper_taxonomy.csv",

        "research_taxonomy":
            "artifacts/taxonomy/research_taxonomy.json",

        "research_topic_popularity":
            "artifacts/features/research_topic_popularity.csv",

        "hybrid_config":
            "artifacts/models/hybrid_config.json",

        "advanced_config":
            "artifacts/models/advanced_recommendation_config.json",

        "scibert_config":
            "artifacts/embeddings/scibert_config.json",

        "explainability_config":
            "artifacts/models/explainability_config.json"
    }

    paths = {
        name: project_root / relative_path
        for name, relative_path in required_files.items()
    }

    # Detect missing artifacts before loading anything.
    missing_files = [
        str(path)
        for path in paths.values()
        if not path.is_file()
    ]

    if missing_files:

        raise FileNotFoundError(
            "Required ResearchHub artifacts are missing:\n"
            + "\n".join(missing_files)
            + "\nRun the required training notebooks first."
        )

    # Preserve sparse representations.
    def load_sparse(name):
        return sparse.csr_matrix(
            sparse.load_npz(paths[name])
        )

    def load_array(name):
        return np.load(
            paths[name],
            allow_pickle=False
        )

    # Publication metadata.
    papers = pd.read_csv(paths["papers"])

    # Training data and classical models.
    train_matrix = load_sparse("train_matrix")

    # Only load trusted, locally generated Joblib files.
    tfidf_vectorizer = joblib.load(
        paths["tfidf_vectorizer"]
    )

    tfidf_matrix = load_sparse("tfidf_matrix")
    user_profiles = load_sparse("user_profiles")
    item_knn_matrix = load_sparse("item_knn_matrix")

    # Matrix factorization.
    with np.load(
        paths["als_factors"],
        allow_pickle=False
    ) as factors:

        als_user_factors = factors["user_factors"]
        als_item_factors = factors["item_factors"]

    artifacts = MLArtifacts(

        papers=papers,

        train_matrix=train_matrix,

        tfidf_vectorizer=tfidf_vectorizer,

        tfidf_matrix=tfidf_matrix,

        user_profiles=user_profiles,

        item_knn_matrix=item_knn_matrix,

        als_user_factors=als_user_factors,

        als_item_factors=als_item_factors,

        scibert_embeddings=load_array(
            "scibert_embeddings"
        ),

        semantic_user_profiles=load_array(
            "semantic_user_profiles"
        ),

        popularity_scores=load_array(
            "popularity_scores"
        ),

        paper_novelty_scores=load_array(
            "paper_novelty_scores"
        ),

        paper_topic_popularity=load_array(
            "paper_topic_popularity"
        ),

        paper_taxonomy=pd.read_csv(
            paths["paper_taxonomy"]
        ),

        research_taxonomy=load_json(
            paths["research_taxonomy"]
        ),

        research_topic_popularity=pd.read_csv(
            paths["research_topic_popularity"]
        ),

        hybrid_config=load_json(
            paths["hybrid_config"]
        ),

        advanced_config=load_json(
            paths["advanced_config"]
        ),

        scibert_config=load_json(
            paths["scibert_config"]
        ),

        explainability_config=load_json(
            paths["explainability_config"]
        ),

        loading_time_seconds=perf_counter() - start
    )

    validate_artifacts(artifacts)

    return artifacts


@lru_cache(maxsize=1)
def get_artifacts() -> MLArtifacts:
    """Reuse the loaded artifacts within the current process."""

    return load_artifacts()


if __name__ == "__main__":

    artifacts = get_artifacts()

    print("RESEARCHHUB ML ARTIFACT LOADER")
    print("=" * 60)

    print("Users:", artifacts.n_users)
    print("Publications:", artifacts.n_papers)

    print(
        "Training interactions:",
        artifacts.train_matrix.nnz
    )

    print(
        "TF-IDF matrix:",
        artifacts.tfidf_matrix.shape
    )

    print(
        "KNN matrix:",
        artifacts.item_knn_matrix.shape
    )

    print(
        "ALS user factors:",
        artifacts.als_user_factors.shape
    )

    print(
        "ALS publication factors:",
        artifacts.als_item_factors.shape
    )

    print(
        "SciBERT embeddings:",
        artifacts.scibert_embeddings.shape
    )

    print(
        "Warm publications:",
        int(artifacts.warm_items.sum())
    )

    print(
        "Cold publications:",
        len(artifacts.cold_paper_ids)
    )

    print("\nHybrid weights:")

    for model, weight in artifacts.hybrid_weights.items():

        print(f"  {model}: {weight:.0%}")

    print(
        "\nArtifact loading time:",
        f"{artifacts.loading_time_seconds:.2f} seconds"
    )

    print("\nAll ML artifacts loaded and validated successfully.")
