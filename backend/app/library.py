"""Personal publication library and researcher activity API."""

from datetime import datetime, timezone
from typing import Annotated, Literal

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Response
)

from pydantic import BaseModel, ConfigDict, StrictBool

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import get_db

from backend.app.models import (
    User,
    Publication,
    LibraryEntry,
    InteractionEvent
)

from backend.app.publications import (
    PublicationSummary,
    load_publication_topics,
    serialize_publication
)


router = APIRouter(
    prefix="/api/library",
    tags=["Personal Library"]
)


PaperID = Annotated[
    int,
    Path(ge=0, le=2147483647)
]


class LibraryUpdate(BaseModel):

    model_config = ConfigDict(extra="forbid")

    saved: StrictBool | None = None
    selected: StrictBool | None = None
    read: StrictBool | None = None


class LibraryState(BaseModel):

    paper_id: int

    saved: bool
    selected: bool
    read: bool

    saved_at: datetime | None = None
    selected_at: datetime | None = None
    read_at: datetime | None = None


class LibraryPublication(PublicationSummary):

    saved: bool
    selected: bool
    read: bool

    saved_at: datetime | None = None
    selected_at: datetime | None = None
    read_at: datetime | None = None


class LibraryResponse(BaseModel):

    total: int
    limit: int
    offset: int
    has_more: bool

    publications: list[LibraryPublication]


def serialize_state(paper_id, entry=None):

    return LibraryState(

        paper_id=paper_id,

        saved=(
            entry is not None
            and entry.saved_at is not None
        ),

        selected=(
            entry is not None
            and entry.selected_at is not None
        ),

        read=(
            entry is not None
            and entry.read_at is not None
        ),

        saved_at=(
            entry.saved_at
            if entry is not None
            else None
        ),

        selected_at=(
            entry.selected_at
            if entry is not None
            else None
        ),

        read_at=(
            entry.read_at
            if entry is not None
            else None
        )
    )


def require_publication(db, paper_id):

    paper = db.get(
        Publication,
        paper_id
    )

    if paper is None:

        raise HTTPException(
            status_code=404,
            detail="Publication not found"
        )

    return paper


def get_personalization_history(db, user_id):
    """Return active positive publication signals."""

    return list(

        db.scalars(

            select(
                LibraryEntry.publication_id
            )

            .where(
                LibraryEntry.user_id == user_id
            )

            .order_by(
                LibraryEntry.publication_id
            )

        ).all()
    )


@router.get(
    "",
    response_model=LibraryResponse
)
def list_library(

    response: Response,

    status: Literal[
        "all", "saved", "selected", "read"
    ] = "all",

    limit: Annotated[
        int,
        Query(ge=1, le=100)
    ] = 20,

    offset: Annotated[
        int,
        Query(ge=0, le=2147483647)
    ] = 0,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):

    conditions = [
        LibraryEntry.user_id == user.id
    ]

    status_columns = {

        "saved": LibraryEntry.saved_at,

        "selected": LibraryEntry.selected_at,

        "read": LibraryEntry.read_at
    }

    if status != "all":

        conditions.append(

            status_columns[status].is_not(None)
        )

    total = int(

        db.scalar(

            select(func.count())

            .select_from(LibraryEntry)

            .where(*conditions)
        )
    )

    rows = db.execute(

        select(
            Publication,
            LibraryEntry
        )

        .join(

            LibraryEntry,

            LibraryEntry.publication_id
            == Publication.id
        )

        .where(*conditions)

        .order_by(

            func.greatest(

                LibraryEntry.saved_at,

                LibraryEntry.selected_at,

                LibraryEntry.read_at

            ).desc().nulls_last(),

            Publication.id
        )

        .offset(offset)

        .limit(limit)

    ).all()

    topics = load_publication_topics(

        db,

        [
            paper.id
            for paper, entry in rows
        ]
    )

    publications = []

    for paper, entry in rows:

        summary = serialize_publication(
            paper,
            topics
        )

        state = serialize_state(
            paper.id,
            entry
        )

        publications.append(

            LibraryPublication(

                **summary.model_dump(),

                **state.model_dump(
                    exclude={"paper_id"}
                )
            )
        )

    response.headers[
        "Cache-Control"
    ] = "no-store"

    return LibraryResponse(

        total=total,

        limit=limit,

        offset=offset,

        has_more=(
            offset + len(publications) < total
        ),

        publications=publications
    )


@router.get(
    "/{paper_id}",
    response_model=LibraryState
)
def get_library_state(

    paper_id: PaperID,

    response: Response,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):

    require_publication(
        db,
        paper_id
    )

    entry = db.get(

        LibraryEntry,

        (user.id, paper_id)
    )

    response.headers[
        "Cache-Control"
    ] = "no-store"

    return serialize_state(
        paper_id,
        entry
    )


@router.put(
    "/{paper_id}",
    response_model=LibraryState
)
def update_library_state(

    paper_id: PaperID,

    payload: LibraryUpdate,

    response: Response,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):

    updates = payload.model_dump(
        exclude_none=True
    )

    if not updates:

        raise HTTPException(
            status_code=422,
            detail="Provide at least one library action"
        )

    require_publication(
        db,
        paper_id
    )

    # Serialize concurrent updates for this account.
    locked_user_id = db.scalar(

        select(User.id)

        .where(User.id == user.id)

        .with_for_update()
    )

    if locked_user_id is None:

        raise HTTPException(
            status_code=404,
            detail="Researcher not found"
        )

    entry = db.get(

        LibraryEntry,

        (user.id, paper_id)
    )

    existing = entry is not None

    if entry is None:

        entry = LibraryEntry(

            user_id=user.id,

            publication_id=paper_id
        )

    fields = {

        "saved": (
            "saved_at", "save", "unsave"
        ),

        "selected": (
            "selected_at", "select", "unselect"
        ),

        "read": (
            "read_at", "read", "unread"
        )
    }

    now = datetime.now(timezone.utc)

    for field, enabled in updates.items():

        timestamp_field, add_event, remove_event = (
            fields[field]
        )

        previous = getattr(
            entry,
            timestamp_field
        )

        # Identical requests do not create duplicate events.
        if enabled == (previous is not None):
            continue

        setattr(

            entry,

            timestamp_field,

            now if enabled else None
        )

        db.add(

            InteractionEvent(

                user_id=user.id,

                publication_id=paper_id,

                event_type=(
                    add_event
                    if enabled
                    else remove_event
                )
            )
        )

    has_activity = any([

        entry.saved_at is not None,

        entry.selected_at is not None,

        entry.read_at is not None
    ])

    if has_activity:

        if not existing:
            db.add(entry)

        result = serialize_state(
            paper_id,
            entry
        )

    else:

        if existing:
            db.delete(entry)

        result = serialize_state(paper_id)

    db.commit()

    response.headers[
        "Cache-Control"
    ] = "no-store"

    return result


@router.post(
    "/{paper_id}/view",
    status_code=204
)
def record_publication_view(

    paper_id: PaperID,

    user: User = Depends(get_current_user),

    db: Session = Depends(get_db)
):

    require_publication(
        db,
        paper_id
    )

    db.add(

        InteractionEvent(

            user_id=user.id,

            publication_id=paper_id,

            event_type="view"
        )
    )

    db.commit()

    return Response(

        status_code=204,

        headers={
            "Cache-Control": "no-store"
        }
    )
