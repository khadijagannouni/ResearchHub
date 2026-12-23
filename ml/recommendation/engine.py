"""Reusable hybrid recommendation and ranking engine."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from sklearn.preprocessing import normalize

from ml.artifact_loader import MLArtifacts, get_artifacts


SUPPORTED_STRATEGIES = (
    "optimized_hybrid",
    "diversity",
    "discovery",
    "topic_popularity"
)


def normalize_candidate_scores(scores, valid_mask):
    """Min-max normalization over eligible publications."""

    scores = np.asarray(scores, dtype=np.float32).ravel()
    normalized = np.zeros_like(scores)
    valid_scores = scores[valid_mask]

    if valid_scores.size == 0:
        return normalized

    minimum = valid_scores.min()
    maximum = valid_scores.max()

    if maximum > minimum:
        normalized[valid_mask] = (
            (valid_scores - minimum) / (maximum - minimum)
        )

    return normalized


class RecommendationEngine:
    """Serve recommendations from trained ML artifacts."""

    def __init__(self, artifacts: MLArtifacts | None = None):

        self.artifacts = (
            artifacts if artifacts is not None else get_artifacts()
        )

        self.n_users = self.artifacts.n_users
        self.n_papers = self.artifacts.n_papers
        self.weights = self.artifacts.hybrid_weights
        self.warm_items = self.artifacts.warm_items

        config = self.artifacts.advanced_config

        self.diversity_lambda = float(
            config["diversity"]["lambda"]
        )
        self.discovery_beta = float(
            config["discovery"]["beta"]
        )
        self.popularity_gamma = float(
            config["topic_popularity"]["gamma"]
        )

        self.candidate_pool_size = 100

        self.diversity_matrix = normalize(
            self.artifacts.tfidf_matrix,
            norm="l2",
            axis=1,
            copy=True
        ).tocsr()

        self.normalized_novelty = normalize_candidate_scores(
            self.artifacts.paper_novelty_scores,
            np.ones(self.n_papers, dtype=bool)
        )

        self.paper_topic_sets = [
            set() for _ in range(self.n_papers)
        ]

        for row in self.artifacts.paper_taxonomy.itertuples(
            index=False
        ):
            self.paper_topic_sets[int(row.paper_id)].add(
                (str(row.domain), str(row.topic))
            )

    def validate_user(self, user_id):

        if (
            isinstance(user_id, (bool, np.bool_))
            or not isinstance(user_id, (int, np.integer))
            or not 0 <= user_id < self.n_users
        ):
            raise ValueError("Invalid dataset user ID")

    def get_known_topics(self, history_ids):

        topics = set()

        for paper_id in history_ids:
            topics.update(
                self.paper_topic_sets[int(paper_id)]
            )

        return topics

    def score_existing_user(self, user_id):

        self.validate_user(user_id)

        a = self.artifacts
        history = a.train_matrix[user_id]
        seen_ids = history.indices.copy()

        candidate_mask = np.ones(
            self.n_papers, dtype=bool
        )
        candidate_mask[seen_ids] = False

        collaborative_mask = candidate_mask & self.warm_items

        raw_scores = {
            "TF-IDF": (
                a.user_profiles[user_id] @ a.tfidf_matrix.T
            ).toarray().ravel(),

            "KNN": (
                history @ a.item_knn_matrix
            ).toarray().ravel(),

            "ALS": (
                a.als_item_factors
                @ a.als_user_factors[user_id]
            ),

            "SciBERT": (
                a.scibert_embeddings
                @ a.semantic_user_profiles[user_id]
            )
        }

        normalized_scores = {}
        contributions = {}

        hybrid_scores = np.zeros(
            self.n_papers, dtype=np.float32
        )

        for model, weight in self.weights.items():

            valid_mask = (
                collaborative_mask
                if model in ("KNN", "ALS")
                else candidate_mask
            )

            normalized_scores[model] = normalize_candidate_scores(
                raw_scores[model], valid_mask
            )

            contributions[model] = (
                weight * normalized_scores[model]
            )

            hybrid_scores += contributions[model]

        hybrid_scores[~candidate_mask] = -np.inf

        return {
            "user_id": int(user_id),
            "seen_ids": seen_ids,
            "candidate_mask": candidate_mask,
            "raw_scores": raw_scores,
            "normalized_scores": normalized_scores,
            "contributions": contributions,
            "hybrid_scores": hybrid_scores,
            "known_topics": self.get_known_topics(seen_ids)
        }

    def _rank_candidates(self, scores):

        eligible_ids = np.flatnonzero(np.isfinite(scores))

        order = np.lexsort((
            eligible_ids,
            -scores[eligible_ids]
        ))

        return eligible_ids[order]

    def _base_record(
        self,
        paper_id,
        rank,
        baseline_rank,
        hybrid_score,
        strategy,
        ranking_score
    ):

        return {
            "paper_id": int(paper_id),
            "title": str(
                self.artifacts.papers.iloc[paper_id]["clean_title"]
            ),
            "rank": int(rank),
            "baseline_rank": int(baseline_rank),
            "strategy": strategy,
            "hybrid_score": float(hybrid_score),
            "ranking_score": float(ranking_score)
        }

    def rank_from_context(
        self,
        context,
        strategy="optimized_hybrid",
        k=10
    ):

        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError("Unsupported strategy")

        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or not 1 <= k <= self.candidate_pool_size
        ):
            raise ValueError("Invalid recommendation count")

        scores = context["hybrid_scores"]
        ranked_ids = self._rank_candidates(scores)

        if len(ranked_ids) < k:
            raise ValueError("Not enough eligible publications")

        candidate_ids = ranked_ids[:self.candidate_pool_size]
        relevance = scores[candidate_ids]

        baseline_ranks = {
            int(paper_id): rank
            for rank, paper_id in enumerate(
                candidate_ids, start=1
            )
        }

        if strategy == "optimized_hybrid":

            return [
                self._base_record(
                    paper_id,
                    rank,
                    rank,
                    scores[paper_id],
                    strategy,
                    scores[paper_id]
                )
                for rank, paper_id in enumerate(
                    ranked_ids[:k], start=1
                )
            ]

        if strategy == "diversity":

            return self._rank_diversity(
                candidate_ids,
                relevance,
                baseline_ranks,
                k
            )

        if strategy == "discovery":

            known_topics = context["known_topics"]

            exploration = np.asarray([
                len(
                    self.paper_topic_sets[paper_id] - known_topics
                ) / len(self.paper_topic_sets[paper_id])
                if self.paper_topic_sets[paper_id]
                else 0.0
                for paper_id in candidate_ids
            ], dtype=np.float32)

            bonus = (
                0.5 * self.normalized_novelty[candidate_ids]
                + 0.5 * exploration
            )

            parameter = self.discovery_beta

        else:

            bonus = self.artifacts.paper_topic_popularity[
                candidate_ids
            ]

            parameter = self.popularity_gamma

        relevance_contribution = (
            (1 - parameter) * relevance
        )

        bonus_contribution = parameter * bonus

        ranking_scores = (
            relevance_contribution + bonus_contribution
        )

        order = np.lexsort((
            candidate_ids,
            -ranking_scores
        ))[:k]

        results = []

        for rank, index in enumerate(order, start=1):

            paper_id = int(candidate_ids[index])

            record = self._base_record(
                paper_id,
                rank,
                baseline_ranks[paper_id],
                scores[paper_id],
                strategy,
                ranking_scores[index]
            )

            evidence = {
                "parameter": parameter,
                "relevance_contribution": float(
                    relevance_contribution[index]
                ),
                "bonus_contribution": float(
                    bonus_contribution[index]
                ),
                "bonus_score": float(bonus[index])
            }

            if strategy == "discovery":

                evidence.update({
                    "novelty": float(
                        self.artifacts.paper_novelty_scores[paper_id]
                    ),
                    "topic_exploration": float(
                        exploration[index]
                    ),
                    "new_topics": [
                        {"domain": domain, "topic": topic}
                        for domain, topic in sorted(
                            self.paper_topic_sets[paper_id]
                            - known_topics
                        )
                    ]
                })

            else:

                evidence["topic_popularity"] = float(
                    bonus[index]
                )

            record["strategy_evidence"] = evidence
            results.append(record)

        return results

    def _rank_diversity(
        self,
        candidate_ids,
        relevance,
        baseline_ranks,
        k
    ):

        normalized_relevance = normalize_candidate_scores(
            relevance,
            np.ones(len(relevance), dtype=bool)
        )

        vectors = self.diversity_matrix[candidate_ids]

        pairwise_similarity = np.clip(
            (vectors @ vectors.T).toarray(), 0, 1
        )

        available = np.ones(len(candidate_ids), dtype=bool)

        max_redundancy = np.zeros(
            len(candidate_ids), dtype=np.float32
        )

        lambda_value = self.diversity_lambda
        results = []

        for step in range(k):

            if step == 0:

                weighted_relevance = normalized_relevance.copy()
                penalties = np.zeros_like(normalized_relevance)

            else:

                weighted_relevance = (
                    lambda_value * normalized_relevance
                )

                penalties = (
                    (1 - lambda_value) * max_redundancy
                )

            selection_scores = weighted_relevance - penalties
            selection_scores[~available] = -np.inf

            index = int(np.argmax(selection_scores))
            paper_id = int(candidate_ids[index])

            record = self._base_record(
                paper_id,
                step + 1,
                baseline_ranks[paper_id],
                relevance[index],
                "diversity",
                selection_scores[index]
            )

            record["strategy_evidence"] = {
                "lambda": lambda_value,
                "normalized_relevance": float(
                    normalized_relevance[index]
                ),
                "weighted_relevance": float(
                    weighted_relevance[index]
                ),
                "maximum_redundancy": float(
                    max_redundancy[index]
                ),
                "redundancy_penalty": float(
                    penalties[index]
                )
            }

            results.append(record)

            available[index] = False

            max_redundancy = np.maximum(
                max_redundancy,
                pairwise_similarity[index]
            )

        return results

    def recommend_existing_user_with_context(
        self,
        user_id,
        strategy="optimized_hybrid",
        k=10
    ):
        """Return recommendations and their original score context."""

        start = perf_counter()

        context = self.score_existing_user(user_id)

        recommendations = self.rank_from_context(
            context,
            strategy=strategy,
            k=k
        )

        response = {
            "user_type": "dataset_researcher",
            "user_id": int(user_id),
            "strategy": strategy,
            "recommendation_count": len(recommendations),
            "generation_time_ms": float(
                (perf_counter() - start) * 1000
            ),
            "recommendations": recommendations
        }

        return response, context

    def recommend_existing_user(
        self,
        user_id,
        strategy="optimized_hybrid",
        k=10
    ):
        """Return recommendations without internal score arrays."""

        response, _ = self.recommend_existing_user_with_context(
            user_id=user_id,
            strategy=strategy,
            k=k
        )

        return response


@lru_cache(maxsize=1)
def get_recommendation_engine():
    return RecommendationEngine()


if __name__ == "__main__":

    engine = get_recommendation_engine()

    print("RESEARCHHUB RECOMMENDATION ENGINE")
    print("=" * 60)

    for strategy in SUPPORTED_STRATEGIES:

        response = engine.recommend_existing_user(
            user_id=0,
            strategy=strategy
        )

        print("\n" + strategy.upper())

        for paper in response["recommendations"]:
            print(
                f"{paper['rank']:2d}. "
                f"[{paper['paper_id']}] {paper['title']}"
            )

        print(
            f"Generation time: "
            f"{response['generation_time_ms']:.2f} ms"
        )

    print("\nAll recommendation strategies executed.")
