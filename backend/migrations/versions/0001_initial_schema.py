"""Create the initial ResearchHub database schema."""

from alembic import op
import sqlalchemy as sa


revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():

    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("email", sa.String(320),
                  nullable=False, unique=True),
        sa.Column("full_name", sa.String(200), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.func.now(), nullable=False),
        sa.Column("onboarding_completed_at",
                  sa.DateTime(timezone=True), nullable=True)
    )

    op.create_table(
        "publications",
        sa.Column("id", sa.Integer(), primary_key=True,
                  autoincrement=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("citeulike_id", sa.String(100), nullable=True),
        sa.Column("source", sa.String(50), nullable=False)
    )

    op.create_table(
        "user_interests",
        sa.Column("id", sa.BigInteger(), primary_key=True,
                  autoincrement=True),
        sa.Column("user_id", sa.Uuid(),
                  sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("interest", sa.String(300), nullable=False),
        sa.Column("normalized_interest", sa.String(600),
                  nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.func.now(), nullable=False),
        sa.UniqueConstraint(
            "user_id", "normalized_interest",
            name="uq_user_interest"
        )
    )

    op.create_index(
        "ix_user_interests_user_id",
        "user_interests", ["user_id"]
    )

    op.create_table(
        "publication_topics",
        sa.Column("publication_id", sa.Integer(),
                  sa.ForeignKey("publications.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("domain", sa.String(150), primary_key=True),
        sa.Column("topic", sa.String(150), primary_key=True)
    )

    op.create_index(
        "ix_publication_topics_domain",
        "publication_topics", ["domain"]
    )

    op.create_index(
        "ix_publication_topics_topic",
        "publication_topics", ["topic"]
    )

    op.create_table(
        "library_entries",
        sa.Column("user_id", sa.Uuid(),
                  sa.ForeignKey("users.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("publication_id", sa.Integer(),
                  sa.ForeignKey("publications.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("saved_at", sa.DateTime(timezone=True),
                  nullable=True),
        sa.Column("selected_at", sa.DateTime(timezone=True),
                  nullable=True),
        sa.Column("read_at", sa.DateTime(timezone=True),
                  nullable=True),
        sa.CheckConstraint(
            "saved_at IS NOT NULL OR "
            "selected_at IS NOT NULL OR read_at IS NOT NULL",
            name="ck_library_has_activity"
        )
    )

    op.create_table(
        "interaction_events",
        sa.Column("id", sa.BigInteger(), primary_key=True,
                  autoincrement=True),
        sa.Column("user_id", sa.Uuid(),
                  sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("publication_id", sa.Integer(),
                  sa.ForeignKey("publications.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("event_type", sa.String(20), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(
            "event_type IN "
            "('view', 'save', 'unsave', "
            "'select', 'unselect', 'read', 'unread')",
            name="ck_interaction_event_type"
        )
    )

    for column in ("user_id", "publication_id", "created_at"):

        op.create_index(
            f"ix_interaction_events_{column}",
            "interaction_events", [column]
        )

    op.create_table(
        "auth_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.Uuid(),
                  sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True),
                  server_default=sa.func.now(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True),
                  nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True),
                  nullable=True)
    )

    op.create_index(
        "ix_auth_sessions_user_id",
        "auth_sessions", ["user_id"]
    )

    op.create_index(
        "ix_auth_sessions_expires_at",
        "auth_sessions", ["expires_at"]
    )


def downgrade():

    op.drop_table("auth_sessions")
    op.drop_table("interaction_events")
    op.drop_table("library_entries")
    op.drop_table("publication_topics")
    op.drop_table("user_interests")
    op.drop_table("publications")
    op.drop_table("users")
