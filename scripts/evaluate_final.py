from pathlib import Path
import time
import re
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

from ml.artifact_loader import get_artifacts
from ml.recommendation.engine import get_recommendation_engine


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final_evaluation"

OUT.mkdir(parents=True, exist_ok=True)

K = 10
started = time.perf_counter()

print("Loading existing trained models...", flush=True)

artifacts = get_artifacts()
engine = get_recommendation_engine()

train = artifacts.train_matrix.tocsr()

validation = load_npz(
    ROOT / "data/splits/validation_matrix.npz"
).tocsr()

assert train.shape == validation.shape
assert train.multiply(validation).nnz == 0

print("Training / validation: no overlap")

n_users, n_papers = train.shape

warm = np.asarray(train.sum(axis=0)).ravel() > 0

models = [
    "Popularity",
    "TF-IDF",
    "Item-KNN",
    "ALS",
    "SciBERT",
    "Equal-weight hybrid",
    "Optimized hybrid",
    "Diversity",
    "Discovery",
    "Topic popularity",
]

rankings = {
    model: np.full((n_users, K), -1, dtype=np.int32)
    for model in models
}


def field(context, name):
    if isinstance(context, dict):
        return context[name]
    return getattr(context, name)


def component(scores, model):

    aliases = {
        "TF-IDF": ["tfidf", "content"],
        "Item-KNN": ["knn", "itemknn"],
        "ALS": ["als", "matrixfactorization"],
        "SciBERT": ["scibert", "semantic"],
    }

    matches = []

    for key, values in scores.items():

        name = re.sub(
            r"[^a-z0-9]", "", str(key).lower()
        )

        if any(alias in name for alias in aliases[model]):
            matches.append(values)

    if len(matches) != 1:
        raise ValueError(
            f"Cannot identify {model}: {list(scores)}"
        )

    return np.asarray(matches[0]).ravel()


def top10(scores, mask):

    scores = np.asarray(scores).ravel()

    ids = np.flatnonzero(
        mask & np.isfinite(scores)
    )

    order = np.lexsort((ids, -scores[ids]))

    return ids[order[:K]]


def extract_ids(response):

    return np.array([
        item["paper_id"]
        for item in response["recommendations"]
    ])


print(f"\nUsers: {n_users:,}")
print(f"Publications: {n_papers:,}")

print("\nFrozen hybrid configuration:")
print(json.dumps(artifacts.hybrid_config, indent=2))

print("\nGenerating recommendations...", flush=True)

for u in range(n_users):

    seen = train.indices[
        train.indptr[u]:train.indptr[u + 1]
    ]

    eligible = np.ones(n_papers, dtype=bool)
    eligible[seen] = False

    optimized, context = (
        engine.recommend_existing_user_with_context(
            user_id=u,
            strategy="optimized_hybrid",
            k=K,
        )
    )

    raw = field(context, "raw_scores")
    normalized = field(context, "normalized_scores")

    current = {
        "Popularity": top10(
            artifacts.popularity_scores,
            eligible & warm,
        ),
        "Optimized hybrid": extract_ids(optimized),
    }

    equal = np.zeros(n_papers, dtype=np.float32)

    for model in ["TF-IDF", "Item-KNN", "ALS", "SciBERT"]:

        collaborative = model in {"Item-KNN", "ALS"}

        mask = eligible & warm if collaborative else eligible

        current[model] = top10(
            component(raw, model),
            mask,
        )

        values = component(normalized, model).copy()
        values[~mask] = 0

        assert np.isfinite(values).all()

        equal += 0.25 * values

    current["Equal-weight hybrid"] = top10(
        equal,
        eligible,
    )

    for label, strategy in [
        ("Diversity", "diversity"),
        ("Discovery", "discovery"),
        ("Topic popularity", "topic_popularity"),
    ]:

        response, _ = (
            engine.recommend_existing_user_with_context(
                user_id=u,
                strategy=strategy,
                k=K,
            )
        )

        current[label] = extract_ids(response)

    for model in models:

        ids = current[model]

        assert len(ids) == K
        assert len(np.unique(ids)) == K
        assert np.all((ids >= 0) & (ids < n_papers))
        assert not np.intersect1d(ids, seen).size

        rankings[model][u] = ids

    if (u + 1) % 500 == 0 or u + 1 == n_users:
        print(
            f"{u + 1:,}/{n_users:,} users",
            flush=True,
        )


# Standard binary-relevance ranking metrics.

positions = np.arange(1, K + 1)
discounts = 1 / np.log2(positions + 1)

novelty = np.asarray(
    artifacts.paper_novelty_scores
).ravel()


def evaluate(matrix, quality=False):

    rows = []

    users = np.flatnonzero(
        np.diff(matrix.indptr) > 0
    )

    for model in models:

        for u in users:

            relevant = matrix.indices[
                matrix.indptr[u]:matrix.indptr[u + 1]
            ]

            ids = rankings[model][u]

            hits = np.isin(ids, relevant).astype(float)

            ideal = min(K, len(relevant))

            found = np.flatnonzero(hits)

            row = {
                "Model": model,
                "User ID": int(u),
                "History size": int(
                    train.indptr[u + 1] - train.indptr[u]
                ),
                "Precision@10": hits.mean(),
                "Recall@10": hits.sum() / len(relevant),
                "NDCG@10": (
                    hits @ discounts
                    / discounts[:ideal].sum()
                ),
                "MAP@10": (
                    (np.cumsum(hits) / positions) @ hits
                    / ideal
                ),
                "MRR@10": (
                    1 / (found[0] + 1)
                    if len(found) else 0
                ),
                "HitRate@10": float(len(found) > 0),
            }

            if quality:

                similarity = cosine_similarity(
                    artifacts.tfidf_matrix[ids]
                )

                pairs = np.triu_indices(K, k=1)

                row["ILD@10"] = (
                    1 - np.clip(
                        similarity[pairs], 0, 1
                    )
                ).mean()

                row["Novelty@10"] = novelty[ids].mean()

            rows.append(row)

    details = pd.DataFrame(rows)

    metrics = [
        column for column in details
        if "@10" in column
    ]

    summary = (
        details.groupby("Model")[metrics]
        .mean()
        .reindex(models)
    )

    summary["Coverage@10"] = [
        np.unique(rankings[model][users]).size / n_papers
        for model in models
    ]

    summary["Evaluated users"] = len(users)

    return summary, details


# Lightweight validation check before opening test data.

print("\nChecking validation NDCG...", flush=True)

val, _ = evaluate(validation)

previous = np.array([
    0.008030,
    0.079020,
    0.125894,
    0.103127,
    0.034198,
    0.156698,
    0.158912,
    0.155989,
    0.154873,
    0.156696,
])

parity = pd.DataFrame({
    "Previous NDCG": previous,
    "Reproduced NDCG": val["NDCG@10"],
})

parity["Difference"] = (
    parity["Previous NDCG"]
    - parity["Reproduced NDCG"]
).abs()

print(parity.round(6).to_string())

parity.to_csv(OUT / "validation_check.csv")

if not (parity["Difference"] <= 0.0001).all():

    raise SystemExit(
        "\nValidation differences require review. "
        "The test matrix has not been opened."
    )

print("\nValidation check passed.")

# Final independent test evaluation.

test = load_npz(
    ROOT / "data/splits/test_matrix.npz"
).tocsr()

assert train.shape == test.shape

assert train.multiply(test).nnz == 0
assert validation.multiply(test).nnz == 0

print("Training / test: no overlap")
print("Validation / test: no overlap")

print("\nEvaluating held-out test set...", flush=True)

results, details = evaluate(test, quality=True)

val.to_csv(OUT / "validation_metrics.csv")

results.to_csv(OUT / "test_metrics.csv")

details.to_csv(
    OUT / "test_user_metrics.csv",
    index=False,
)

comparison = pd.DataFrame({
    "Validation": val["NDCG@10"],
    "Test": results["NDCG@10"],
})

comparison.to_csv(OUT / "ndcg_comparison.csv")

np.savez_compressed(
    OUT / "frozen_rankings.npz",
    **rankings,
)

print("\nFINAL HELD-OUT RESULTS")
print("=" * 80)

print(results.round(6).to_string())

# Export comparison figures.

ax = comparison.plot.barh(figsize=(10, 7))

ax.set_title("Validation versus held-out test NDCG@10")
ax.set_xlabel("NDCG@10")

plt.tight_layout()

plt.savefig(
    OUT / "ndcg_comparison.png",
    dpi=200,
)

plt.close()

ax = results[
    ["Precision@10", "Recall@10"]
].plot.barh(figsize=(10, 7))

ax.set_title("Held-out precision and recall")

plt.tight_layout()

plt.savefig(
    OUT / "precision_recall.png",
    dpi=200,
)

plt.close()

ax = results["Coverage@10"].plot.barh(
    figsize=(10, 7)
)

ax.set_title("Recommendation catalog coverage")
ax.set_xlabel("Catalog coverage")

plt.tight_layout()

plt.savefig(
    OUT / "catalog_coverage.png",
    dpi=200,
)

plt.close()

elapsed = time.perf_counter() - started

print(f"\nTotal evaluation time: {elapsed:.2f} seconds")
print("Results saved to:", OUT)

print("\nRESEARCHHUB FINAL EVALUATION COMPLETED")
