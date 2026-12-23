"""Database session management."""

from sqlalchemy.orm import sessionmaker

from backend.app.database import engine


SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False
)


def get_db():
    """Provide one database session per request."""

    with SessionLocal() as session:
        try:
            yield session
        except Exception:
            session.rollback()
            raise
