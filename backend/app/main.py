
from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from backend.app.database import engine

app = FastAPI(
    title="ResearchHub API",
    description=(
        "An intelligent research paper recommendation "
        "system using Machine Learning, Deep Learning "
        "and Agentic AI."
    ),
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "application": "ResearchHub",
        "version": "0.1.0"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "ResearchHub Backend"
    }


@app.get("/api/health/database")
def database_health():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "healthy",
            "database": "PostgreSQL"
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Database connection unavailable"
        )

# ResearchHub authentication router
from backend.app.auth import router as auth_router

app.include_router(auth_router)

# ResearchHub profile router
from backend.app.profile import router as profile_router

app.include_router(profile_router)

# ResearchHub publications router
from backend.app.publications import router as publications_router

app.include_router(publications_router)

# ResearchHub library router
from backend.app.library import router as library_router

app.include_router(library_router)

# ResearchHub recommendations router
from backend.app.recommendations import router as recommendations_router

app.include_router(recommendations_router)

# ResearchHub publication access router
from backend.app.publication_access import router as publication_access_router

app.include_router(publication_access_router)


# ResearchHub conversational assistant API
from backend.app.assistant import router as assistant_router

app.include_router(assistant_router)
