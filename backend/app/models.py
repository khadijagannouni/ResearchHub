"""ResearchHub database models."""

from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column
)


class Base(DeclarativeBase):
    pass


class User(Base):

    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(
        Uuid, primary_key=True, default=uuid4
    )

    email: Mapped[str] = mapped_column(
        String(320), unique=True, nullable=False
    )

    full_name: Mapped[str] = mapped_column(
        String(200), nullable=False
    )

    password_hash: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    onboarding_completed_at: Mapped[datetime | None] = (
        mapped_column(DateTime(timezone=True))
    )


class UserInterest(Base):

    __tablename__ = "user_interests"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "normalized_interest",
            name="uq_user_interest"
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False
    )

    interest: Mapped[str] = mapped_column(
        String(300), nullable=False
    )

    normalized_interest: Mapped[str] = mapped_column(
        String(600), nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )


class Publication(Base):

    __tablename__ = "publications"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        autoincrement=False
    )

    title: Mapped[str] = mapped_column(
        Text, nullable=False
    )

    abstract: Mapped[str] = mapped_column(
        Text, nullable=False, default=""
    )

    citeulike_id: Mapped[str | None] = mapped_column(
        String(100)
    )

    source: Mapped[str] = mapped_column(
        String(50), nullable=False, default="CiteULike-a"
    )


class PublicationTopic(Base):

    __tablename__ = "publication_topics"

    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publications.id", ondelete="CASCADE"),
        primary_key=True
    )

    domain: Mapped[str] = mapped_column(
        String(150), primary_key=True, index=True
    )

    topic: Mapped[str] = mapped_column(
        String(150), primary_key=True, index=True
    )


class LibraryEntry(Base):

    __tablename__ = "library_entries"

    __table_args__ = (
        CheckConstraint(
            "saved_at IS NOT NULL OR "
            "selected_at IS NOT NULL OR "
            "read_at IS NOT NULL",
            name="ck_library_has_activity"
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        primary_key=True
    )

    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publications.id", ondelete="CASCADE"),
        primary_key=True
    )

    saved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    selected_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )

    read_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )


class InteractionEvent(Base):

    __tablename__ = "interaction_events"

    __table_args__ = (
        CheckConstraint(
            "event_type IN "
            "('view', 'save', 'unsave', "
            "'select', 'unselect', 'read', 'unread')",
            name="ck_interaction_event_type"
        ),
    )

    id: Mapped[int] = mapped_column(
        BigInteger, primary_key=True, autoincrement=True
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    publication_id: Mapped[int] = mapped_column(
        ForeignKey("publications.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )

    event_type: Mapped[str] = mapped_column(
        String(20), nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True
    )


class AuthSession(Base):

    __tablename__ = "auth_sessions"

    token_hash: Mapped[str] = mapped_column(
        String(64), primary_key=True
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"),
        index=True,
        nullable=False
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )

    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True
    )

    revoked_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True)
    )
