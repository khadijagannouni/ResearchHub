"""Research interest onboarding and profile management."""

from datetime import datetime, timezone
from typing import Annotated
import unicodedata

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response
)

from pydantic import BaseModel, ConfigDict, Field

from sqlalchemy import select, delete
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import get_db

from backend.app.models import (
    User,
    UserInterest,
    PublicationTopic
)


router = APIRouter(
    prefix="/api/profile",
    tags=["Researcher Profile"]
)


InterestText = Annotated[
    str,
    Field(max_length=300)
]


class InterestsUpdate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    interests: list[InterestText] = Field(
        max_length=50
    )

    skip: bool = False


class InterestsResponse(BaseModel):

    interests: list[str]

    onboarding_completed: bool

    onboarding_completed_at: datetime | None


class ResearchDomainResponse(BaseModel):

    domain: str

    topics: list[str]


def normalize_interests(interests):

    cleaned = []
    seen = set()

    for raw_interest in interests:

        if any(
            unicodedata.category(character) in {"Cc", "Cs"}
            for character in raw_interest
        ):

            raise HTTPException(
                status_code=422,
                detail="Research interests contain invalid characters"
            )

        interest = " ".join(
            raw_interest.split()
        )

        if not interest:
            continue

        normalized = interest.casefold()

        if len(normalized) > 600:

            raise HTTPException(
                status_code=422,
                detail="Research interest is too long"
            )

        if normalized not in seen:

            cleaned.append(
                (interest, normalized)
            )

            seen.add(normalized)

    return cleaned


def get_user_interests(db, user_id):

    return list(
        db.scalars(
            select(UserInterest.interest)
            .where(
                UserInterest.user_id == user_id
            )
            .order_by(UserInterest.id)
        ).all()
    )


def serialize_interests(user, interests):

    return InterestsResponse(
        interests=interests,

        onboarding_completed=(
            user.onboarding_completed_at is not None
        ),

        onboarding_completed_at=(
            user.onboarding_completed_at
        )
    )


@router.get(
    "/interests",
    response_model=InterestsResponse
)
def read_interests(
    response: Response,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    interests = get_user_interests(
        db,
        user.id
    )

    response.headers["Cache-Control"] = "no-store"

    return serialize_interests(
        user,
        interests
    )


@router.put(
    "/interests",
    response_model=InterestsResponse
)
def update_interests(
    payload: InterestsUpdate,
    response: Response,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    cleaned = normalize_interests(
        payload.interests
    )

    if payload.skip and cleaned:

        raise HTTPException(
            status_code=422,
            detail="Cannot skip and submit interests simultaneously"
        )

    if not cleaned and not payload.skip:

        raise HTTPException(
            status_code=422,
            detail=(
                "Choose at least one research interest "
                "or explicitly skip onboarding"
            )
        )

    # Serialize concurrent profile updates.
    locked_user = db.scalar(
        select(User)
        .where(User.id == user.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )

    if locked_user is None:

        raise HTTPException(
            status_code=404,
            detail="Researcher profile not found"
        )

    # Replace this user's interests only.
    db.execute(
        delete(UserInterest).where(
            UserInterest.user_id == user.id
        )
    )

    for interest, normalized in cleaned:

        db.add(
            UserInterest(
                user_id=user.id,
                interest=interest,
                normalized_interest=normalized
            )
        )

    if locked_user.onboarding_completed_at is None:

        locked_user.onboarding_completed_at = (
            datetime.now(timezone.utc)
        )

    db.commit()

    response.headers["Cache-Control"] = "no-store"

    return serialize_interests(
        locked_user,
        [
            interest
            for interest, _ in cleaned
        ]
    )


@router.get(
    "/topics",
    response_model=list[ResearchDomainResponse]
)
def list_research_topics(
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    pairs = db.execute(
        select(
            PublicationTopic.domain,
            PublicationTopic.topic
        )
        .distinct()
        .order_by(
            PublicationTopic.domain,
            PublicationTopic.topic
        )
    ).all()

    grouped = {}

    for domain, topic in pairs:

        grouped.setdefault(
            domain,
            []
        ).append(topic)

    return [
        ResearchDomainResponse(
            domain=domain,
            topics=topics
        )
        for domain, topics in grouped.items()
    ]
