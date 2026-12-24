"""Personalized recommendation and explanation API."""

from typing import Annotated, Any, Literal
import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Response
)

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import get_db
from backend.app.models import User, Publication

from backend.app.profile import get_user_interests
from backend.app.library import get_personalization_history

from backend.app.publications import (
    load_publication_topics,
    serialize_publication
)

from ml.explainability.service import (
    get_explainability_service
)


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/recommendations",
    tags=["Recommendations"]
)


Strategy = Literal[
    "optimized_hybrid",
    "diversity",
    "discovery",
    "topic_popularity"
]


STRATEGIES = [

    {
        "id": "optimized_hybrid",
        "name": "For you",
        "description": (
            "Publications ranked by personalized research relevance."
        )
    },

    {
        "id": "diversity",
        "name": "Diversify",
        "description": (
            "Balance relevance with reduced textual redundancy."
        )
    },

    {
        "id": "discovery",
        "name": "Discover",
        "description": (
            "Explore less frequently selected publications "
            "and topics outside your observed profile."
        )
    },

    {
        "id": "topic_popularity",
        "name": "Historical popularity",
        "description": (
            "Combine relevance with historical research topic "
            "engagement, not current temporal trends."
        )
    }
]


def load_researcher_profile(db, user_id):
    """Retrieve a consistent snapshot of active research preferences."""

    account = db.execute(

        select(User.onboarding_completed_at)

        .where(User.id == user_id)

        .with_for_update(read=True)

    ).one_or_none()

    if account is None:

        raise HTTPException(
            status_code=401,
            detail="Researcher account not found"
        )

    if account[0] is None:

        raise HTTPException(
            status_code=409,
            detail="Complete or skip research interest onboarding first"
        )

    interests = get_user_interests(
        db,
        user_id
    )

    history = get_personalization_history(
        db,
        user_id
    )

    # Release the profile lock before machine learning computation.
    db.commit()

    return interests, history


def load_recommendation_service():

    try:

        return get_explainability_service()

    except (FileNotFoundError, ValueError):

        logger.exception(
            "ResearchHub recommendation artifacts are unavailable"
        )

        raise HTTPException(
            status_code=503,
            detail="Recommendation service is unavailable"
        ) from None


def protect_collaborative_evidence(record):
    """Suppress small historical co-selection counts."""

    explanation = record.get("explanation") or {}

    evidence = explanation.get("evidence") or {}

    collaborative = evidence.get("collaborative") or {}

    knn = collaborative.get("knn") or {}

    for publication in knn.get(
        "supporting_publications", []
    ):

        count = publication.get(
            "co_selection_count"
        )

        if count is not None and count < 5:

            publication["co_selection_count"] = None


def enrich_publications(db, recommendations):
    """Attach publication metadata using batched database queries."""

    if not recommendations:
        return recommendations

    paper_ids = [
        item["paper_id"]
        for item in recommendations
    ]

    papers = db.scalars(

        select(Publication).where(
            Publication.id.in_(paper_ids)
        )

    ).all()

    paper_lookup = {
        paper.id: paper
        for paper in papers
    }

    if set(paper_ids) != set(paper_lookup):

        raise HTTPException(
            status_code=503,
            detail="Publication catalog is not aligned with ML artifacts"
        )

    topics = load_publication_topics(
        db,
        paper_ids
    )

    enriched = []

    # Preserve the original machine learning ranking.
    for record in recommendations:

        paper = paper_lookup[
            record["paper_id"]
        ]

        summary = serialize_publication(
            paper,
            topics
        )

        result = {
            **record,
            **summary.model_dump()
        }

        protect_collaborative_evidence(result)

        enriched.append(result)

    return enriched


def exhausted_catalog_response(
    service,
    interests,
    history,
    strategy,
    k
):
    """Return an empty result when every publication is selected."""

    return {

        "schema_version": "1.0",

        "user_type": "application_user",

        "requested_strategy": strategy,

        "strategy": strategy,

        "ranking_source": "catalog_exhausted",

        "declared_interests": interests,

        "history_size": len(history),

        "available_models": [],

        "effective_weights": {
            model: 0.0
            for model in service.engine.weights
        },

        "personalized_count": 0,

        "fallback_count": 0,

        "recommendation_count": 0,

        "requested_k": k,

        "generation_time_ms": 0.0,

        "explanation_time_ms": 0.0,

        "total_time_ms": 0.0,

        "recommendations": []
    }


@router.get("/strategies")
def list_strategies(
    user: User = Depends(get_current_user)
):

    return STRATEGIES


@router.get("")
def get_recommendations(

    response: Response,

    strategy: Strategy = "optimized_hybrid",

    k: Annotated[
        int,
        Query(ge=1, le=100)
    ] = 10,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)

) -> dict[str, Any]:
    """Generate recommendations for the authenticated account."""

    response.headers["Cache-Control"] = "no-store"

    interests, history = load_researcher_profile(
        db,
        user.id
    )

    service = load_recommendation_service()

    n_papers = service.engine.n_papers

    if any(
        paper_id < 0 or paper_id >= n_papers
        for paper_id in history
    ):

        raise HTTPException(
            status_code=503,
            detail="Publication history is not aligned with ML artifacts"
        )

    remaining = n_papers - len(history)

    if remaining == 0:

        return exhausted_catalog_response(
            service,
            interests,
            history,
            strategy,
            k
        )

    actual_k = min(k, remaining)

    # Use the application's own interests and history.
    # Never assign the account a CiteULike-a dataset identity.

    result = service.recommend_application_user(

        interests=interests,

        selected_paper_ids=history,

        strategy=strategy,

        k=actual_k
    )

    result["recommendations"] = enrich_publications(

        db,

        result["recommendations"]
    )

    result["requested_k"] = k

    return result
