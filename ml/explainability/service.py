"""Evidence-based recommendation explanations."""

from functools import lru_cache
from time import perf_counter
import json

import numpy as np

from ml.recommendation.engine import get_recommendation_engine
from ml.recommendation.dynamic import (
    DynamicRecommendationEngine,
    get_dynamic_engine
)


class ExplainabilityService:

    def __init__(self, engine=None, dynamic_engine=None):

        self.engine = (
            engine if engine is not None
            else get_recommendation_engine()
        )

        if dynamic_engine is not None:
            self.dynamic_engine = dynamic_engine
        elif engine is not None:
            self.dynamic_engine = DynamicRecommendationEngine(
                self.engine
            )
        else:
            self.dynamic_engine = get_dynamic_engine()

        self.artifacts = self.engine.artifacts

        self.feature_names = (
            self.artifacts.tfidf_vectorizer.get_feature_names_out()
        )

        self.train_csc = self.artifacts.train_matrix.tocsc()

    def get_title(self, paper_id):

        return str(
            self.artifacts.papers.iloc[paper_id]["clean_title"]
        )

    def get_research_topics(self, paper_id):

        return [
            {"domain": domain, "topic": topic}
            for domain, topic in sorted(
                self.engine.paper_topic_sets[paper_id]
            )
        ]

    def get_profile_vectors(self, context):

        if "profile" in context:

            profile = context["profile"]

            return {
                "lexical": profile["lexical_profile"],
                "semantic": profile["semantic_profile"],
                "als": profile["als_profile"],
                "interests": profile["interests"]
            }

        user_id = context["user_id"]

        return {
            "lexical": self.artifacts.user_profiles[user_id],
            "semantic": (
                self.artifacts.semantic_user_profiles[user_id]
            ),
            "als": self.artifacts.als_user_factors[user_id],
            "interests": []
        }

    def get_model_contributions(self, paper_id, context):

        weights = context.get(
            "effective_weights", self.engine.weights
        )

        hybrid_score = float(
            context["hybrid_scores"][paper_id]
        )

        components = []

        for model, weight in weights.items():

            contribution = float(
                context["contributions"][model][paper_id]
            )

            components.append({
                "model": model,
                "configured_weight": float(
                    self.engine.weights[model]
                ),
                "effective_weight": float(weight),
                "raw_score": float(
                    context["raw_scores"][model][paper_id]
                ),
                "normalized_score": float(
                    context["normalized_scores"][model][paper_id]
                ),
                "weighted_contribution": contribution,
                "contribution_percentage": (
                    contribution / hybrid_score * 100
                    if hybrid_score > 0 else 0.0
                )
            })

        components.sort(
            key=lambda item: -item["weighted_contribution"]
        )

        np.testing.assert_allclose(
            sum(
                item["weighted_contribution"]
                for item in components
            ),
            hybrid_score,
            rtol=1e-6,
            atol=1e-7
        )

        return components

    def get_content_evidence(
        self, paper_id, context, vectors, top_n=5
    ):

        a = self.artifacts

        products = vectors["lexical"].multiply(
            a.tfidf_matrix[paper_id]
        ).tocoo()

        expected_score = float(
            context["raw_scores"]["TF-IDF"][paper_id]
        )

        np.testing.assert_allclose(
            float(products.sum()),
            expected_score,
            rtol=1e-5,
            atol=1e-7
        )

        positive = np.flatnonzero(products.data > 0)

        order = positive[np.lexsort((
            products.col[positive],
            -products.data[positive]
        ))[:top_n]]

        feature_ids = products.col[order]
        history_ids = context["seen_ids"]

        history_support = np.asarray(
            a.tfidf_matrix[history_ids][
                :, feature_ids
            ].getnnz(axis=0)
        ).ravel()

        dynamic_profile = context.get("profile")
        keywords = []

        for index, support in zip(order, history_support):

            feature_id = int(products.col[index])

            from_interests = (
                dynamic_profile is not None
                and bool(
                    dynamic_profile["interest_profile"][
                        0, feature_id
                    ] > 0
                )
            )

            keywords.append({
                "keyword": str(self.feature_names[feature_id]),
                "contribution": float(products.data[index]),
                "supporting_publications": int(support),
                "from_declared_interests": from_interests
            })

        return {
            "tfidf_similarity": expected_score,
            "matching_terms": int(len(positive)),
            "keywords": keywords
        }

    def get_semantic_evidence(
        self, paper_id, context, vectors, top_n=3
    ):

        a = self.artifacts
        history_ids = context["seen_ids"]
        target = a.scibert_embeddings[paper_id]

        profile_score = float(
            target @ vectors["semantic"]
        )

        np.testing.assert_allclose(
            profile_score,
            context["raw_scores"]["SciBERT"][paper_id],
            rtol=1e-5,
            atol=1e-7
        )

        if len(history_ids) == 0:
            return {
                "profile_similarity": profile_score,
                "related_publications": []
            }

        history_vectors = a.scibert_embeddings[history_ids]

        denominators = (
            np.linalg.norm(history_vectors, axis=1)
            * np.linalg.norm(target)
        )

        similarities = np.divide(
            history_vectors @ target,
            denominators,
            out=np.zeros(len(history_ids), dtype=np.float32),
            where=denominators > 0
        )

        similarities = np.clip(similarities, -1, 1)

        valid = np.flatnonzero(
            (denominators > 0) & (history_ids != paper_id)
        )

        order = valid[np.lexsort((
            history_ids[valid],
            -similarities[valid]
        ))[:top_n]]

        return {
            "profile_similarity": profile_score,
            "related_publications": [
                {
                    "paper_id": int(history_ids[index]),
                    "title": self.get_title(history_ids[index]),
                    "cosine_similarity": float(
                        similarities[index]
                    )
                }
                for index in order
            ]
        }

    def get_collaborative_evidence(
        self, paper_id, context, vectors, top_n=3
    ):

        a = self.artifacts
        history_ids = context["seen_ids"]

        similarities = a.item_knn_matrix[
            history_ids
        ][:, paper_id].toarray().ravel()

        if "user_id" in context:

            interaction_weights = a.train_matrix[
                context["user_id"]
            ][:, history_ids].toarray().ravel()

        else:

            interaction_weights = np.ones(
                len(history_ids), dtype=np.float32
            )

        products = similarities * interaction_weights

        knn_score = float(products.sum())

        np.testing.assert_allclose(
            knn_score,
            context["raw_scores"]["KNN"][paper_id],
            rtol=1e-5,
            atol=1e-7
        )

        positive = np.flatnonzero(products > 0)

        order = positive[np.lexsort((
            history_ids[positive],
            -products[positive]
        ))[:top_n]]

        target_users = self.train_csc[:, paper_id].indices

        supporting_papers = []

        for index in order:

            historical_id = int(history_ids[index])

            supporting_users = self.train_csc[
                :, historical_id
            ].indices

            co_selections = len(
                np.intersect1d(target_users, supporting_users)
            )

            supporting_papers.append({
                "paper_id": historical_id,
                "title": self.get_title(historical_id),
                "item_similarity": float(similarities[index]),
                "contribution": float(products[index]),
                "co_selection_count": int(co_selections)
            })

        factor_products = (
            vectors["als"].astype(np.float64)
            * a.als_item_factors[paper_id].astype(np.float64)
        )

        als_score = float(factor_products.sum())

        np.testing.assert_allclose(
            als_score,
            context["raw_scores"]["ALS"][paper_id],
            rtol=1e-5,
            atol=1e-6
        )

        return {
            "knn": {
                "raw_score": knn_score,
                "supporting_publication_count": int(len(positive)),
                "supporting_publications": supporting_papers
            },
            "als": {
                "raw_score": als_score,
                "latent_dimensions": int(len(factor_products)),
                "positive_contribution": float(
                    factor_products[factor_products > 0].sum()
                ),
                "negative_contribution": float(
                    factor_products[factor_products < 0].sum()
                )
            }
        }

    def get_strategy_reason(self, record):

        strategy = record["strategy"]
        evidence = record.get("strategy_evidence", {})

        if strategy == "diversity":

            title = "Diversity-aware selection"

            if record["rank"] == 1:

                text = (
                    "This publication was selected first "
                    "using personalized relevance."
                )

            else:

                text = (
                    "This publication was selected by balancing "
                    "relevance against textual redundancy with "
                    "earlier recommendations. Its maximum "
                    "similarity to earlier selections is "
                    f"{evidence['maximum_redundancy']:.3f}."
                )

        elif strategy == "discovery":

            title = "Research discovery"

            text = (
                "The discovery strategy considers personalized "
                "relevance, historical publication rarity "
                "and topic exploration."
            )

            new_topics = evidence.get("new_topics", [])

            if new_topics:

                names = ", ".join(
                    item["topic"] for item in new_topics
                )

                text += (
                    " Topics outside your observed "
                    f"research profile include: {names}."
                )

        elif strategy == "topic_popularity":

            title = "Historical research popularity"

            text = (
                "This publication was ranked using personalized "
                "relevance and historical research topic "
                "popularity. Its normalized topic popularity "
                f"score is {evidence['topic_popularity']:.3f}. "
                "This reflects historical dataset engagement, "
                "not a current research trend."
            )

        else:

            return None

        return {
            "type": strategy,
            "title": title,
            "text": text
        }

    def explain_record(self, record, context):

        result = dict(record)
        paper_id = int(record["paper_id"])

        if not 0 <= paper_id < self.engine.n_papers:
            raise ValueError("Invalid publication ID")

        if not context["candidate_mask"][paper_id]:
            raise ValueError(
                "Cannot explain a previously selected paper"
            )

        result["research_topics"] = self.get_research_topics(
            paper_id
        )

        if record.get("ranking_source") == "popularity_fallback":

            count = int(
                self.artifacts.popularity_scores[paper_id]
            )

            text = (
                "This publication is shown using historical "
                "popularity rather than personalized model "
                f"scores. It was selected by {count} users "
                "in the training dataset."
            )

            result["dominant_model"] = None

            result["explanation"] = {
                "available": True,
                "summary": text,
                "reasons": [{
                    "type": "popularity_fallback",
                    "title": "Historically popular",
                    "text": text
                }],
                "model_contributions": [],
                "evidence": {
                    "training_selection_count": count
                }
            }

            return result

        vectors = self.get_profile_vectors(context)

        components = self.get_model_contributions(
            paper_id, context
        )

        np.testing.assert_allclose(
            record["hybrid_score"],
            context["hybrid_scores"][paper_id],
            rtol=1e-6,
            atol=1e-7
        )

        contributions = {
            item["model"]: item["weighted_contribution"]
            for item in components
        }

        reasons = []
        content = None
        semantic = None
        collaborative = None

        if contributions["TF-IDF"] > 0:

            content = self.get_content_evidence(
                paper_id, context, vectors
            )

            keywords = content["keywords"]

            if keywords:

                names = ", ".join(
                    item["keyword"] for item in keywords
                )

                reasons.append({
                    "type": "content_similarity",
                    "title": "Matches your research profile",
                    "text": (
                        "This publication shares scientific "
                        "vocabulary with your research profile: "
                        f"{names}."
                    )
                })

        if contributions["SciBERT"] > 0:

            semantic = self.get_semantic_evidence(
                paper_id, context, vectors
            )

            related = semantic["related_publications"]

            if related:

                reasons.append({
                    "type": "semantic_similarity",
                    "title": "Related to your selected papers",
                    "text": (
                        "The closest publication in your selection "
                        "history in SciBERT embedding space is "
                        f"'{related[0]['title']}'."
                    )
                })

        if (
            contributions["KNN"] > 0
            or contributions["ALS"] > 0
        ):

            collaborative = self.get_collaborative_evidence(
                paper_id, context, vectors
            )

            supporting = collaborative[
                "knn"
            ]["supporting_publications"]

            if contributions["KNN"] > 0 and supporting:

                reasons.append({
                    "type": "knn_collaborative",
                    "title": "Related selection patterns",
                    "text": (
                        "Historical selection patterns connect "
                        "this publication with "
                        f"'{supporting[0]['title']}', "
                        "which you previously selected."
                    )
                })

            if contributions["ALS"] > 0:

                reasons.append({
                    "type": "als_collaborative",
                    "title": "Learned research preferences",
                    "text": (
                        "Matrix factorization supports this "
                        "recommendation through learned "
                        "publication selection patterns."
                    )
                })

        strategy_reason = self.get_strategy_reason(record)

        if strategy_reason is not None:
            reasons.append(strategy_reason)

        result["dominant_model"] = (
            components[0]["model"]
            if record["hybrid_score"] > 0
            else None
        )

        result["explanation"] = {
            "available": bool(reasons),
            "summary": (
                " ".join(item["text"] for item in reasons)
                if reasons
                else "No positive recommendation evidence was available."
            ),
            "reasons": reasons,
            "model_contributions": components,
            "evidence": {
                "content": content,
                "semantic": semantic,
                "collaborative": collaborative,
                "strategy": record.get("strategy_evidence")
            }
        }

        return result

    def enrich_response(self, response, context):

        start = perf_counter()

        enriched = dict(response)
        enriched["schema_version"] = "1.0"

        enriched["recommendations"] = [
            self.explain_record(record, context)
            for record in response["recommendations"]
        ]

        enriched["explanation_time_ms"] = float(
            (perf_counter() - start) * 1000
        )

        enriched["total_time_ms"] = (
            response["generation_time_ms"]
            + enriched["explanation_time_ms"]
        )

        json.dumps(
            enriched,
            ensure_ascii=False,
            allow_nan=False
        )

        return enriched

    def recommend_existing(
        self,
        user_id,
        strategy="optimized_hybrid",
        k=10
    ):

        response, context = (
            self.engine.recommend_existing_user_with_context(
                user_id=user_id,
                strategy=strategy,
                k=k
            )
        )

        return self.enrich_response(response, context)

    def recommend_application_user(
        self,
        interests=None,
        selected_paper_ids=None,
        strategy="optimized_hybrid",
        k=10
    ):

        response, context = self.dynamic_engine.recommend_with_context(
            interests=interests,
            selected_paper_ids=selected_paper_ids,
            strategy=strategy,
            k=k
        )

        return self.enrich_response(response, context)


@lru_cache(maxsize=1)
def get_explainability_service():
    return ExplainabilityService()


if __name__ == "__main__":

    service = get_explainability_service()

    scenarios = [
        (
            "BENCHMARK RESEARCHER",
            service.recommend_existing(user_id=0)
        ),
        (
            "NEW AI RESEARCHER",
            service.recommend_application_user(
                interests=["machine learning", "neural networks"]
            )
        ),
        (
            "ACTIVE BIOINFORMATICS RESEARCHER",
            service.recommend_application_user(
                interests=["protein interactions"],
                selected_paper_ids=[4926, 9422],
                strategy="discovery"
            )
        ),
        (
            "POPULARITY FALLBACK",
            service.recommend_application_user()
        )
    ]

    for name, response in scenarios:

        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)

        paper = response["recommendations"][0]

        print("Title:", paper["title"])
        print("Dominant model:", paper["dominant_model"])

        print("\nWHY THIS PUBLICATION?\n")

        for reason in paper["explanation"]["reasons"]:

            print(reason["title"])
            print(reason["text"])
            print()

        print(
            f"Explanation time: "
            f"{response['explanation_time_ms']:.2f} ms"
        )

        print(
            f"Total time: "
            f"{response['total_time_ms']:.2f} ms"
        )

    print("\nAll explainability scenarios executed.")
