"""Bounded, read-only research tools for the ResearchHub agent."""

from typing import Literal
from uuid import UUID

import json

import numpy as np

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
)

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Publication
from backend.app.profile import get_user_interests
from backend.app.library import get_personalization_history

from backend.app import publication_access

from ml.artifact_loader import get_artifacts
from ml.explainability.service import get_explainability_service


# ==========================================
# TOOL ARGUMENT VALIDATION
# ==========================================

Strategy = Literal[
    "optimized_hybrid",
    "diversity",
    "discovery",
    "topic_popularity",
]


class ToolArguments(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )


class SearchArguments(ToolArguments):

    query: str = Field(
        min_length=1,
        max_length=300,
        description="Scientific search terms.",
    )

    limit: int = Field(
        default=5,
        ge=1,
        le=10,
    )


class PublicationArguments(ToolArguments):

    paper_id: int = Field(
        ge=0,
        le=2147483647,
        description="Internal ResearchHub publication ID.",
    )


class ProfileArguments(ToolArguments):

    pass


class RecommendationArguments(ToolArguments):

    strategy: Strategy = "optimized_hybrid"

    limit: int = Field(
        default=5,
        ge=1,
        le=10,
    )


class ExplanationArguments(PublicationArguments):

    strategy: Strategy = "optimized_hybrid"


class FullTextArguments(PublicationArguments):

    offset: int = Field(
        default=0,
        ge=0,
        le=6000000,
        description="Character offset for additional article text.",
    )


TOOL_DEFINITIONS = {

    "search_catalog": (
        SearchArguments,
        (
            "Search the scientific publication catalog using "
            "TF-IDF relevance. Returns publication IDs, titles "
            "and abstract excerpts."
        ),
    ),

    "get_publication": (
        PublicationArguments,
        (
            "Retrieve a publication's available abstract and "
            "catalog metadata using its ResearchHub paper ID."
        ),
    ),

    "get_research_profile": (
        ProfileArguments,
        (
            "Retrieve the authenticated researcher's declared "
            "interests and active publication history size."
        ),
    ),

    "recommend_publications": (
        RecommendationArguments,
        (
            "Generate personalized recommendations with the "
            "trained hybrid recommendation system. Excludes "
            "publications in the researcher's active library history."
        ),
    ),

    "explain_recommendation": (
        ExplanationArguments,
        (
            "Retrieve actual model evidence for a publication "
            "in the researcher's current top-ten recommendations."
        ),
    ),

    "get_full_text": (
        FullTextArguments,
        (
            "Retrieve a bounded portion of an eligible licensed "
            "article's text. Use only when full article evidence "
            "is requested or necessary."
        ),
    ),
}


def get_tool_definitions():
    """Provider-independent tool schemas."""

    return [
        {
            "name": name,
            "description": description,
            "parameters": arguments.model_json_schema(),
        }
        for name, (arguments, description)
        in TOOL_DEFINITIONS.items()
    ]


# ==========================================
# SHARED SERIALIZATION
# ==========================================

def safe_text(value):

    if not isinstance(value, str):
        return ""

    return value.replace("\x00", " ").strip()


def bounded_text(value, limit):

    text = safe_text(value)

    return {
        "text": text[:limit],
        "truncated": len(text) > limit,
        "total_characters": len(text),
    }


def publication_reference(paper):

    return f"P{paper.id}"


def publication_record(paper, abstract_limit=6000):

    return {
        "paper_id": paper.id,
        "reference": publication_reference(paper),
        "title": safe_text(paper.title),
        "source": paper.source,
        "evidence_type": "abstract",
        "abstract": bounded_text(
            paper.abstract,
            abstract_limit,
        ),
    }


class ToolError(Exception):

    pass


# ==========================================
# ACCOUNT-SCOPED RESEARCH TOOLS
# ==========================================

class ResearchTools:

    def __init__(
        self,
        db: Session,
        user_id: UUID,
    ):

        self.db = db

        # This identity must come from authenticated
        # application context, never model arguments.

        self.user_id = user_id


    def require_publication(self, paper_id):

        paper = self.db.get(
            Publication,
            paper_id,
        )

        if paper is None:

            raise ToolError(
                "Publication not found in ResearchHub."
            )

        return paper


    def publication_map(self, paper_ids):

        if not paper_ids:
            return {}

        records = self.db.scalars(
            select(Publication).where(
                Publication.id.in_(paper_ids)
            )
        ).all()

        return {
            paper.id: paper
            for paper in records
        }


    # --------------------------------------
    # TOOL 1: Scientific literature search
    # --------------------------------------

    def search_catalog(self, query, limit=5):

        artifacts = get_artifacts()

        vector = artifacts.tfidf_vectorizer.transform(
            [query]
        )

        if vector.nnz == 0:

            return {
                "query": query,
                "retrieval_method": "tfidf",
                "publications": [],
                "notice": (
                    "The query has no recognized catalog "
                    "vocabulary. Try alternative scientific terms."
                ),
            }

        scores = (
            artifacts.tfidf_matrix @ vector.T
        ).toarray().ravel()

        candidates = np.flatnonzero(
            np.isfinite(scores) & (scores > 0)
        )

        if not candidates.size:

            return {
                "query": query,
                "retrieval_method": "tfidf",
                "publications": [],
                "notice": "No relevant catalog evidence found.",
            }

        order = np.lexsort((
            candidates,
            -scores[candidates],
        ))

        ranked_ids = [
            int(item)
            for item in candidates[order[:limit]]
        ]

        records = self.publication_map(ranked_ids)

        publications = []

        for paper_id in ranked_ids:

            paper = records.get(paper_id)

            if paper is None:
                continue

            record = publication_record(
                paper,
                abstract_limit=2000,
            )

            record["retrieval_score"] = float(
                scores[paper_id]
            )

            publications.append(record)

        return {
            "query": query,
            "retrieval_method": "tfidf",
            "matching_candidates": int(candidates.size),
            "publications": publications,
            "notice": (
                "Results are lexical content matches, "
                "not a comprehensive literature review."
            ),
        }


    # --------------------------------------
    # TOOL 2: Publication details
    # --------------------------------------

    def get_publication(self, paper_id):

        paper = self.require_publication(paper_id)

        return publication_record(paper)


    # --------------------------------------
    # TOOL 3: Research profile
    # --------------------------------------

    def get_research_profile(self):

        interests = get_user_interests(
            self.db,
            self.user_id,
        )

        history = get_personalization_history(
            self.db,
            self.user_id,
        )

        return {
            "declared_interests": interests,
            "history_size": len(set(history)),
            "notice": (
                "Only the authenticated researcher's "
                "active personalization profile is used."
            ),
        }


    # --------------------------------------
    # TOOL 4: Personalized recommendations
    # --------------------------------------

    def recommend_publications(
        self,
        strategy="optimized_hybrid",
        limit=5,
    ):

        interests = get_user_interests(
            self.db,
            self.user_id,
        )

        history = get_personalization_history(
            self.db,
            self.user_id,
        )

        remaining = max(
            0,
            get_artifacts().n_papers
            - len(set(history)),
        )

        k = min(limit, remaining)

        if k == 0:

            return {
                "requested_strategy": strategy,
                "recommendations": [],
                "notice": "No unseen publications remain.",
            }

        service = get_explainability_service()

        response = service.recommend_application_user(
            interests=interests,
            selected_paper_ids=history,
            strategy=strategy,
            k=k,
        )

        recommendations = response["recommendations"]

        records = self.publication_map([
            int(item["paper_id"])
            for item in recommendations
        ])

        results = []

        for item in recommendations:

            paper_id = int(item["paper_id"])

            paper = records.get(paper_id)

            if paper is None:
                continue

            explanation = item["explanation"]

            results.append({

                **publication_record(
                    paper,
                    abstract_limit=1800,
                ),

                "rank": int(item["rank"]),

                "strategy": item["strategy"],

                "ranking_source": item.get(
                    "ranking_source",
                    response.get("ranking_source"),
                ),

                "hybrid_score": item.get("hybrid_score"),

                "recommendation_evidence": {

                    "summary": safe_text(
                        explanation["summary"]
                    ),

                    "reasons": [
                        {
                            "type": reason["type"],
                            "title": safe_text(
                                reason["title"]
                            ),
                            "text": safe_text(
                                reason["text"]
                            ),
                        }
                        for reason
                        in explanation["reasons"]
                    ],

                    "model_contributions": [
                        {
                            "model": model["model"],
                            "weighted_contribution":
                                model["weighted_contribution"],
                            "contribution_percentage":
                                model["contribution_percentage"],
                        }
                        for model
                        in explanation["model_contributions"]
                    ],
                },
            })

        return {
            "requested_strategy": strategy,
            "ranking_source": response.get(
                "ranking_source"
            ),
            "personalized_count": response.get(
                "personalized_count"
            ),
            "fallback_count": response.get(
                "fallback_count"
            ),
            "recommendations": results,
            "notice": (
                "Recommendations are ranked suggestions, "
                "not probabilities of relevance."
            ),
        }


    # --------------------------------------
    # TOOL 5: Explain recommendation
    # --------------------------------------

    def explain_recommendation(
        self,
        paper_id,
        strategy="optimized_hybrid",
    ):

        self.require_publication(paper_id)

        result = self.recommend_publications(
            strategy=strategy,
            limit=10,
        )

        recommendation = next(
            (
                item
                for item in result["recommendations"]
                if item["paper_id"] == paper_id
            ),
            None,
        )

        if recommendation is None:

            return {
                "paper_id": paper_id,
                "status": "not_currently_recommended",
                "notice": (
                    "This publication is not in the "
                    "current top-ten recommendation list "
                    "for the requested strategy. No "
                    "recommendation reason will be invented."
                ),
            }

        return {
            "status": "available",
            "paper_id": paper_id,
            "reference": recommendation["reference"],
            "title": recommendation["title"],
            "rank": recommendation["rank"],
            "strategy": recommendation["strategy"],
            "ranking_source":
                recommendation["ranking_source"],
            "hybrid_score":
                recommendation["hybrid_score"],
            "evidence":
                recommendation["recommendation_evidence"],
        }


    # --------------------------------------
    # TOOL 6: Licensed full article text
    # --------------------------------------

    def get_full_text(
        self,
        paper_id,
        offset=0,
    ):

        paper = self.require_publication(paper_id)

        title = safe_text(paper.title)

        metadata = publication_access.get_metadata(
            title
        )

        article = (
            publication_access.retrieve_article_text(
                metadata
            )
        )

        if article.get("status") != "available":

            return {
                "paper_id": paper_id,
                "reference": publication_reference(
                    paper
                ),
                "title": title,
                "status": "unavailable",
                "reason": article.get(
                    "reason",
                    "Licensed article text is unavailable.",
                ),
                "publisher_url": metadata.get(
                    "publisher_url"
                ),
                "free_full_text_url": metadata.get(
                    "free_full_text_url"
                ),
                "pdf_url": metadata.get("pdf_url"),
                "notice": (
                    "Do not answer as though the full "
                    "article was read. Retrieve the catalog "
                    "abstract separately if needed."
                ),
            }

        text = "\n\n".join(
            safe_text(block.get("text"))
            for block in article.get("blocks", [])
        )

        if offset > len(text):

            raise ToolError(
                "Article offset exceeds available text."
            )

        limit = 12000

        end = min(
            offset + limit,
            len(text),
        )

        return {
            "status": "available",
            "paper_id": paper_id,
            "reference": publication_reference(
                paper
            ),
            "title": article.get("title", title),
            "evidence_type": "licensed_article_text",
            "text": text[offset:end],
            "offset": offset,
            "total_characters": len(text),
            "next_offset": (
                end if end < len(text) else None
            ),
            "source_url": article.get("source_url"),
            "license_url": article.get("license_url"),
            "attribution": article.get("attribution"),
            "notice": (
                "This is a bounded portion of the "
                "licensed article text. Figures, equations "
                "and supplementary material may be omitted. "
                "Retrieve subsequent portions when necessary."
            ),
        }


    # --------------------------------------
    # Validated tool dispatcher
    # --------------------------------------

    def run(self, tool_name, arguments):

        if tool_name not in TOOL_DEFINITIONS:

            return {
                "status": "error",
                "error": "Unknown research tool.",
            }

        schema = TOOL_DEFINITIONS[tool_name][0]

        try:

            validated = schema.model_validate(
                arguments
            )

        except ValidationError:

            return {
                "status": "error",
                "tool": tool_name,
                "error": "Invalid tool arguments.",
            }

        handlers = {
            "search_catalog":
                self.search_catalog,

            "get_publication":
                self.get_publication,

            "get_research_profile":
                self.get_research_profile,

            "recommend_publications":
                self.recommend_publications,

            "explain_recommendation":
                self.explain_recommendation,

            "get_full_text":
                self.get_full_text,
        }

        try:

            result = handlers[tool_name](
                **validated.model_dump()
            )

            response = {
                "status": "ok",
                "tool": tool_name,
                "data": result,
            }

            # Ensure strict JSON compatibility before
            # returning evidence to a language model.

            json.dumps(
                response,
                allow_nan=False,
            )

            return response

        except ToolError as exc:

            return {
                "status": "error",
                "tool": tool_name,
                "error": str(exc),
            }

        except publication_access.ProviderError:

            return {
                "status": "error",
                "tool": tool_name,
                "error": (
                    "External scientific services "
                    "are temporarily unavailable."
                ),
            }
