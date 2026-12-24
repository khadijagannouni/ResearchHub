"""Publication catalog, search and filtering API."""

from typing import Annotated
import unicodedata

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
    Path
)

from pydantic import BaseModel

from sqlalchemy import (
    select,
    func,
    or_,
    case
)

from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import get_db

from backend.app.models import (
    User,
    Publication,
    PublicationTopic
)


router = APIRouter(
    prefix="/api/publications",
    tags=["Publications"]
)


class TopicResponse(BaseModel):

    domain: str
    topic: str


class PublicationSummary(BaseModel):

    paper_id: int
    title: str
    abstract_preview: str
    citeulike_id: str | None
    source: str
    research_topics: list[TopicResponse]


class PublicationDetail(PublicationSummary):

    abstract: str


class PublicationSearchResponse(BaseModel):

    query: str
    domain: str | None
    topic: str | None

    total: int
    limit: int
    offset: int
    has_more: bool

    publications: list[PublicationSummary]


def clean_search_value(value):

    if value is None:
        return None

    if any(
        unicodedata.category(character) in {"Cc", "Cs"}
        for character in value
    ):

        raise HTTPException(
            status_code=422,
            detail="Search contains invalid characters"
        )

    value = " ".join(value.split())

    return value or None


def load_publication_topics(db, paper_ids):
    """Retrieve topics in one query rather than one per paper."""

    if not paper_ids:
        return {}

    rows = db.execute(

        select(
            PublicationTopic.publication_id,
            PublicationTopic.domain,
            PublicationTopic.topic
        )

        .where(
            PublicationTopic.publication_id.in_(
                paper_ids
            )
        )

        .order_by(
            PublicationTopic.publication_id,
            PublicationTopic.domain,
            PublicationTopic.topic
        )

    ).all()

    grouped = {}

    for paper_id, domain, topic in rows:

        grouped.setdefault(
            paper_id,
            []
        ).append(
            TopicResponse(
                domain=domain,
                topic=topic
            )
        )

    return grouped


def serialize_publication(paper, topics):

    abstract = paper.abstract or ""

    preview = abstract[:400]

    if len(abstract) > 400:

        preview += "..."

    return PublicationSummary(

        paper_id=paper.id,

        title=paper.title,

        abstract_preview=preview,

        citeulike_id=paper.citeulike_id,

        source=paper.source,

        research_topics=topics.get(
            paper.id,
            []
        )
    )


@router.get(
    "",
    response_model=PublicationSearchResponse
)
def search_publications(

    q: Annotated[
        str,
        Query(max_length=200)
    ] = "",

    domain: Annotated[
        str | None,
        Query(max_length=150)
    ] = None,

    topic: Annotated[
        str | None,
        Query(max_length=150)
    ] = None,

    limit: Annotated[
        int,
        Query(ge=1, le=100)
    ] = 20,

    offset: Annotated[
        int,
        Query(ge=0)
    ] = 0,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):
    """Search scientific publications with optional topic filters."""

    q = clean_search_value(q) or ""

    domain = clean_search_value(domain)
    topic = clean_search_value(topic)

    conditions = []

    title_match = None

    # Case-insensitive literal keyword matching.
    if q:

        title_match = Publication.title.icontains(
            q,
            autoescape=True
        )

        abstract_match = Publication.abstract.icontains(
            q,
            autoescape=True
        )

        conditions.append(
            or_(
                title_match,
                abstract_match
            )
        )

    # Domain and topic must match the same taxonomy record.
    if domain or topic:

        taxonomy_query = select(
            PublicationTopic.publication_id
        ).where(
            PublicationTopic.publication_id
            == Publication.id
        )

        if domain:

            taxonomy_query = taxonomy_query.where(

                func.lower(PublicationTopic.domain)

                == domain.lower()
            )

        if topic:

            taxonomy_query = taxonomy_query.where(

                func.lower(PublicationTopic.topic)

                == topic.lower()
            )

        conditions.append(
            taxonomy_query.exists()
        )

    count_query = select(
        func.count()
    ).select_from(
        Publication
    ).where(
        *conditions
    )

    total = int(db.scalar(count_query))

    query = select(
        Publication
    ).where(
        *conditions
    )

    # Prioritize matches in publication titles.
    if title_match is not None:

        query = query.order_by(

            case(
                (title_match, 0),
                else_=1
            ),

            Publication.id
        )

    else:

        query = query.order_by(
            Publication.id
        )

    query = query.offset(
        offset
    ).limit(
        limit
    )

    papers = db.scalars(query).all()

    topics = load_publication_topics(

        db,

        [paper.id for paper in papers]
    )

    results = [

        serialize_publication(
            paper,
            topics
        )

        for paper in papers
    ]

    return PublicationSearchResponse(

        query=q,

        domain=domain,

        topic=topic,

        total=total,

        limit=limit,

        offset=offset,

        has_more=(
            offset + len(results) < total
        ),

        publications=results
    )


@router.get(
    "/{paper_id}",
    response_model=PublicationDetail
)
def get_publication(

    paper_id: Annotated[
        int,
        Path(ge=0)
    ],

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):
    """Retrieve a complete scientific publication record."""

    paper = db.get(
        Publication,
        paper_id
    )

    if paper is None:

        raise HTTPException(
            status_code=404,
            detail="Publication not found"
        )

    topics = load_publication_topics(
        db,
        [paper_id]
    )

    summary = serialize_publication(
        paper,
        topics
    )

    return PublicationDetail(

        **summary.model_dump(),

        abstract=paper.abstract or ""
    )
