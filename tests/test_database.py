"""PostgreSQL schema and catalog integration tests."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from sqlalchemy import inspect, select, func
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.database import engine
from backend.app.models import (
    User,
    UserInterest,
    Publication,
    PublicationTopic,
    LibraryEntry,
    InteractionEvent,
    AuthSession
)


@pytest.fixture
def db():

    connection = engine.connect()
    transaction = connection.begin()

    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint"
    )

    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def user(db):

    account = User(
        email=f"test-{uuid4().hex}@example.invalid",
        full_name="Test Researcher",
        password_hash="test-placeholder-not-a-real-password"
    )

    db.add(account)
    db.flush()

    return account


def test_database_tables():

    expected = {
        "users",
        "user_interests",
        "publications",
        "publication_topics",
        "library_entries",
        "interaction_events",
        "auth_sessions"
    }

    actual = set(inspect(engine).get_table_names())

    assert expected.issubset(actual)


def test_publication_catalog(db):

    ids = db.scalars(
        select(Publication.id).order_by(Publication.id)
    ).all()

    assert ids == list(range(16980))

    paper = db.get(Publication, 4926)

    assert paper is not None
    assert paper.title


def test_publication_taxonomy(db):

    count = db.scalar(
        select(func.count()).select_from(PublicationTopic)
    )

    classified = db.scalar(
        select(
            func.count(
                func.distinct(PublicationTopic.publication_id)
            )
        )
    )

    assert count == 19980
    assert classified == 9782


def test_user_creation(db, user):

    assert user.id is not None
    assert user.created_at is not None
    assert user.onboarding_completed_at is None

    stored = db.get(User, user.id)

    assert stored.email == user.email


def test_research_interest(db, user):

    interest = UserInterest(
        user_id=user.id,
        interest="Machine Learning",
        normalized_interest="machine learning"
    )

    db.add(interest)
    db.flush()

    assert interest.id is not None


def test_duplicate_interest_rejected(db, user):

    db.add(
        UserInterest(
            user_id=user.id,
            interest="Machine Learning",
            normalized_interest="machine learning"
        )
    )

    db.flush()

    with pytest.raises(IntegrityError):

        with db.begin_nested():

            db.add(
                UserInterest(
                    user_id=user.id,
                    interest="machine learning",
                    normalized_interest="machine learning"
                )
            )

            db.flush()


def test_library_entry(db, user):

    entry = LibraryEntry(
        user_id=user.id,
        publication_id=4926,
        saved_at=datetime.now(timezone.utc)
    )

    db.add(entry)
    db.flush()

    assert entry.saved_at is not None
    assert entry.read_at is None


def test_interaction_event(db, user):

    event = InteractionEvent(
        user_id=user.id,
        publication_id=4926,
        event_type="read"
    )

    db.add(event)
    db.flush()

    assert event.id is not None
    assert event.created_at is not None


def test_auth_session_storage(db, user):

    session = AuthSession(
        token_hash=uuid4().hex + uuid4().hex,
        user_id=user.id,
        expires_at=(
            datetime.now(timezone.utc)
            + timedelta(hours=24)
        )
    )

    db.add(session)
    db.flush()

    assert len(session.token_hash) == 64
    assert session.revoked_at is None


def test_invalid_publication_rejected(db, user):

    with pytest.raises(IntegrityError):

        with db.begin_nested():

            db.add(
                LibraryEntry(
                    user_id=user.id,
                    publication_id=-1,
                    saved_at=datetime.now(timezone.utc)
                )
            )

            db.flush()
