"""Dynamic personalization for real ResearchHub accounts."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from ml.recommendation.engine import (
    SUPPORTED_STRATEGIES,
    get_recommendation_engine,
    normalize_candidate_scores
)


class DynamicRecommendationEngine:

    def __init__(self, engine=None):

        self.engine = (
            engine if engine is not None
            else get_recommendation_engine()
        )

        self.artifacts = self.engine.artifacts
        self.n_papers = self.engine.n_papers

        self.interest_weight = 0.5
        self.history_weight = 0.5

        self.als_regularization = 0.1
        self.als_confidence = 2.0

        warm_factors = self.artifacts.als_item_factors[
            self.engine.warm_items
        ].astype(np.float64)

        self.als_gram = warm_factors.T @ warm_factors

    def validate_interests(self, interests=None):

        if interests is None:
            return []

        if isinstance(interests, str):
            raise ValueError(
                "Interests must be a collection of strings"
            )

        cleaned = []
        seen = set()

        for interest in interests:

            if not isinstance(interest, str):
                raise ValueError(
                    "Each interest must be a string"
                )

            interest = " ".join(interest.split())

            if not interest:
                continue

            if len(interest) > 300:
                raise ValueError("Research interest too long")

            key = interest.casefold()

            if key not in seen:
                cleaned.append(interest)
                seen.add(key)

        if len(cleaned) > 50:
            raise ValueError("Too many research interests")

        return cleaned

    def validate_history(self, selected_paper_ids=None):

        if selected_paper_ids is None:
            return np.array([], dtype=np.int64)

        validated = []

        for paper_id in selected_paper_ids:

            if (
                isinstance(paper_id, (bool, np.bool_))
                or not isinstance(paper_id, (int, np.integer))
                or not 0 <= paper_id < self.n_papers
            ):
                raise ValueError(
                    f"Invalid publication ID: {paper_id}"
                )

            validated.append(int(paper_id))

        return np.asarray(
            sorted(set(validated)),
            dtype=np.int64
        )

    def _empty_lexical_profile(self):

        return sparse.csr_matrix(
            (1, self.artifacts.tfidf_matrix.shape[1]),
            dtype=np.float32
        )

    def build_interest_profile(self, interests):

        if not interests:
            return self._empty_lexical_profile()

        vectors = self.artifacts.tfidf_vectorizer.transform(
            interests
        ).tocsr()

        valid_rows = (
            np.asarray(vectors.getnnz(axis=1)).ravel() > 0
        )

        if not valid_rows.any():
            return self._empty_lexical_profile()

        profile = sparse.csr_matrix(
            vectors[valid_rows].mean(axis=0),
            dtype=np.float32
        )

        return normalize(
            profile, norm="l2", axis=1
        ).tocsr()

    def build_history_profile(self, history_ids):

        if len(history_ids) == 0:
            return self._empty_lexical_profile()

        profile = sparse.csr_matrix(
            self.artifacts.tfidf_matrix[
                history_ids
            ].mean(axis=0),
            dtype=np.float32
        )

        return normalize(
            profile, norm="l2", axis=1
        ).tocsr()

    def combine_lexical_profiles(
        self,
        interest_profile,
        history_profile
    ):

        if interest_profile.nnz > 0 and history_profile.nnz > 0:

            combined = (
                self.interest_weight * interest_profile
                + self.history_weight * history_profile
            )

        elif interest_profile.nnz > 0:

            combined = interest_profile.copy()

        else:

            combined = history_profile.copy()

        return normalize(
            combined, norm="l2", axis=1
        ).tocsr()

    def build_semantic_profile(self, history_ids):

        embeddings = self.artifacts.scibert_embeddings

        if len(history_ids) == 0:
            return np.zeros(
                embeddings.shape[1], dtype=np.float32
            )

        profile = embeddings[history_ids].mean(axis=0)
        magnitude = np.linalg.norm(profile)

        if magnitude > 0:
            profile = profile / magnitude

        return np.asarray(profile, dtype=np.float32)

    def fold_in_als(self, history_ids):

        factors = self.artifacts.als_item_factors
        n_factors = factors.shape[1]

        warm_history = history_ids[
            self.engine.warm_items[history_ids]
        ]

        if len(warm_history) == 0:
            return np.zeros(n_factors, dtype=np.float32)

        selected_factors = factors[
            warm_history
        ].astype(np.float64)

        confidence = self.als_confidence

        system_matrix = (
            self.als_gram
            + (confidence - 1)
            * (selected_factors.T @ selected_factors)
            + self.als_regularization * np.eye(n_factors)
        )

        target = confidence * selected_factors.sum(axis=0)

        user_factors = np.linalg.solve(
            system_matrix, target
        )

        return user_factors.astype(np.float32)

    def get_known_topics(self, interests, history_ids):

        known_topics = self.engine.get_known_topics(history_ids)

        declared = {
            interest.casefold() for interest in interests
        }

        taxonomy_pairs = self.artifacts.paper_taxonomy[
            ["domain", "topic"]
        ].drop_duplicates()

        for domain, topic in taxonomy_pairs.itertuples(
            index=False, name=None
        ):

            if (
                str(domain).casefold() in declared
                or str(topic).casefold() in declared
            ):
                known_topics.add(
                    (str(domain), str(topic))
                )

        return known_topics

    def build_profile(
        self,
        interests=None,
        selected_paper_ids=None
    ):

        interests = self.validate_interests(interests)

        history_ids = self.validate_history(
            selected_paper_ids
        )

        interest_profile = self.build_interest_profile(interests)
        history_profile = self.build_history_profile(history_ids)

        lexical_profile = self.combine_lexical_profiles(
            interest_profile, history_profile
        )

        return {
            "interests": interests,
            "history_ids": history_ids,
            "interest_profile": interest_profile,
            "history_profile": history_profile,
            "lexical_profile": lexical_profile,
            "semantic_profile": self.build_semantic_profile(
                history_ids
            ),
            "als_profile": self.fold_in_als(history_ids),
            "known_topics": self.get_known_topics(
                interests, history_ids
            )
        }

    def score_profile(
        self,
        interests=None,
        selected_paper_ids=None
    ):

        profile = self.build_profile(
            interests=interests,
            selected_paper_ids=selected_paper_ids
        )

        a = self.artifacts
        history_ids = profile["history_ids"]

        candidate_mask = np.ones(
            self.n_papers, dtype=bool
        )
        candidate_mask[history_ids] = False

        collaborative_mask = (
            candidate_mask & self.engine.warm_items
        )

        interaction_row = sparse.csr_matrix(
            (
                np.ones(len(history_ids), dtype=np.float32),
                (
                    np.zeros(len(history_ids), dtype=np.int64),
                    history_ids
                )
            ),
            shape=(1, self.n_papers)
        )

        raw_scores = {
            "TF-IDF": (
                profile["lexical_profile"] @ a.tfidf_matrix.T
            ).toarray().ravel(),

            "KNN": (
                interaction_row @ a.item_knn_matrix
            ).toarray().ravel(),

            "ALS": (
                a.als_item_factors @ profile["als_profile"]
            ),

            "SciBERT": (
                a.scibert_embeddings @ profile["semantic_profile"]
            )
        }

        normalized_scores = {}
        available_models = []

        for model, scores in raw_scores.items():

            valid_mask = (
                collaborative_mask
                if model in ("KNN", "ALS")
                else candidate_mask
            )

            normalized = normalize_candidate_scores(
                scores, valid_mask
            )

            normalized_scores[model] = normalized

            if normalized.size and normalized.max() > 0:
                available_models.append(model)

        available_weight = sum(
            self.engine.weights[model]
            for model in available_models
        )

        effective_weights = {
            model: (
                self.engine.weights[model] / available_weight
                if model in available_models and available_weight > 0
                else 0.0
            )
            for model in self.engine.weights
        }

        hybrid_scores = np.zeros(
            self.n_papers, dtype=np.float32
        )

        contributions = {}

        for model, weight in effective_weights.items():

            contributions[model] = (
                weight * normalized_scores[model]
            )

            hybrid_scores += contributions[model]

        hybrid_scores[~candidate_mask] = -np.inf

        if not available_models:
            ranking_source = "popularity_fallback"
        elif len(history_ids) == 0:
            ranking_source = "declared_interests"
        else:
            ranking_source = "dynamic_hybrid"

        return {
            "profile": profile,
            "seen_ids": history_ids,
            "candidate_mask": candidate_mask,
            "raw_scores": raw_scores,
            "normalized_scores": normalized_scores,
            "contributions": contributions,
            "effective_weights": effective_weights,
            "available_models": available_models,
            "hybrid_scores": hybrid_scores,
            "known_topics": profile["known_topics"],
            "ranking_source": ranking_source
        }

    def _popularity_records(
        self,
        excluded_ids,
        k,
        start_rank=1
    ):

        mask = np.ones(self.n_papers, dtype=bool)

        mask[np.asarray(
            excluded_ids, dtype=np.int64
        )] = False

        eligible_ids = np.flatnonzero(mask)

        popularity = self.artifacts.popularity_scores

        order = np.lexsort((
            eligible_ids,
            -popularity[eligible_ids].astype(np.float64)
        ))

        selected = eligible_ids[order[:k]]

        return [
            {
                "paper_id": int(paper_id),
                "title": str(
                    self.artifacts.papers.iloc[
                        paper_id
                    ]["clean_title"]
                ),
                "rank": rank,
                "baseline_rank": None,
                "strategy": "popularity_fallback",
                "ranking_source": "popularity_fallback",
                "hybrid_score": None,
                "ranking_score": float(popularity[paper_id]),
                "strategy_evidence": {
                    "training_selection_count": int(
                        popularity[paper_id]
                    )
                }
            }
            for rank, paper_id in enumerate(
                selected, start=start_rank
            )
        ]

    def recommend_with_context(
        self,
        interests=None,
        selected_paper_ids=None,
        strategy="optimized_hybrid",
        k=10
    ):

        start = perf_counter()

        if strategy not in SUPPORTED_STRATEGIES:
            raise ValueError("Unsupported strategy")

        if (
            isinstance(k, (bool, np.bool_))
            or not isinstance(k, (int, np.integer))
            or not 1 <= k <= self.engine.candidate_pool_size
        ):
            raise ValueError("Invalid recommendation count")

        k = int(k)

        context = self.score_profile(
            interests=interests,
            selected_paper_ids=selected_paper_ids
        )

        history_ids = context["seen_ids"]

        if context["candidate_mask"].sum() < k:
            raise ValueError("Not enough eligible publications")

        ranking_source = context["ranking_source"]
        recommendations = []

        if ranking_source != "popularity_fallback":

            ranking_context = context.copy()

            if ranking_source == "declared_interests":

                scores = context["hybrid_scores"].copy()

                scores[
                    context["raw_scores"]["TF-IDF"] <= 0
                ] = -np.inf

                ranking_context["hybrid_scores"] = scores

            eligible_count = int(
                np.isfinite(
                    ranking_context["hybrid_scores"]
                ).sum()
            )

            personalized_count = min(k, eligible_count)

            if personalized_count > 0:

                recommendations = self.engine.rank_from_context(
                    ranking_context,
                    strategy=strategy,
                    k=personalized_count
                )

            for record in recommendations:
                record["ranking_source"] = ranking_source

        personalized_count = len(recommendations)

        if personalized_count < k:

            excluded_ids = list(history_ids) + [
                record["paper_id"]
                for record in recommendations
            ]

            recommendations.extend(
                self._popularity_records(
                    excluded_ids=excluded_ids,
                    k=k - personalized_count,
                    start_rank=personalized_count + 1
                )
            )

        response = {
            "user_type": "application_user",
            "requested_strategy": strategy,
            "strategy": (
                strategy if personalized_count > 0
                else "popularity_fallback"
            ),
            "ranking_source": ranking_source,
            "declared_interests": context["profile"]["interests"],
            "history_size": int(len(history_ids)),
            "available_models": context["available_models"],
            "effective_weights": context["effective_weights"],
            "personalized_count": personalized_count,
            "fallback_count": k - personalized_count,
            "recommendation_count": len(recommendations),
            "generation_time_ms": float(
                (perf_counter() - start) * 1000
            ),
            "recommendations": recommendations
        }

        return response, context

    def recommend(
        self,
        interests=None,
        selected_paper_ids=None,
        strategy="optimized_hybrid",
        k=10
    ):

        response, _ = self.recommend_with_context(
            interests=interests,
            selected_paper_ids=selected_paper_ids,
            strategy=strategy,
            k=k
        )

        return response


@lru_cache(maxsize=1)
def get_dynamic_engine():
    return DynamicRecommendationEngine()


if __name__ == "__main__":

    engine = get_dynamic_engine()

    scenarios = [
        ("Empty profile", [], []),
        ("AI researcher", [
            "machine learning",
            "neural networks",
            "artificial intelligence"
        ], []),
        ("Bioinformatics researcher", [
            "protein interactions",
            "molecular docking",
            "structural biology"
        ], []),
        ("History only", [], [0, 4926]),
        ("Interests and history", [
            "protein interactions",
            "bioinformatics"
        ], [4926, 9422]),
        ("Unsupported vocabulary", [
            "zzzxxyyunrecognizedresearchterm"
        ], [])
    ]

    for name, interests, history in scenarios:

        response = engine.recommend(
            interests=interests,
            selected_paper_ids=history
        )

        print("\n" + name.upper())
        print("Ranking source:", response["ranking_source"])
        print("Effective weights:", response["effective_weights"])

        for paper in response["recommendations"]:
            print(
                f"{paper['rank']:2d}. "
                f"[{paper['paper_id']}] {paper['title']}"
            )

    print("\nAll dynamic personalization scenarios executed.")
