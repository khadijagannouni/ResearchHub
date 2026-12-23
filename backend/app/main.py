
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
