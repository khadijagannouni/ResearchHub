# ResearchHub Backend

## Architecture

ResearchHub uses FastAPI, SQLAlchemy, Alembic and PostgreSQL.

The recommendation service integrates trained TF-IDF, item-based
KNN, implicit ALS and SciBERT artifacts with a dynamic application
user profile and rule-based explanations.

Application accounts have independent UUID identities and are
never assigned existing CiteULike-a researcher identities.

## Database

The PostgreSQL database contains seven application tables:

- users
- user_interests
- publications
- publication_topics
- library_entries
- interaction_events
- auth_sessions

The publication catalog contains 16,980 publications and
19,980 publication-taxonomy associations.

## Authentication

Authentication uses salted scrypt password hashes and opaque
bearer session tokens. Only token hashes are stored in PostgreSQL.
Sessions expire after 24 hours and can be revoked through logout.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Backend health |
| GET | /api/health/database | Database health |
| POST | /api/auth/register | Account registration |
| POST | /api/auth/login | Account login |
| GET | /api/auth/me | Authenticated account |
| POST | /api/auth/logout | Session revocation |
| GET | /api/profile/interests | Retrieve research interests |
| PUT | /api/profile/interests | Update research interests |
| GET | /api/profile/topics | Research taxonomy |
| GET | /api/publications | Browse and search publications |
| GET | /api/publications/{paper_id} | Publication details |
| GET | /api/library | Personal publication library |
| GET | /api/library/{paper_id} | Publication activity status |
| PUT | /api/library/{paper_id} | Update activity status |
| POST | /api/library/{paper_id}/view | Record a view |
| GET | /api/recommendations | Personalized recommendations |
| GET | /api/recommendations/strategies | Recommendation modes |

## Recommendation strategies

- optimized_hybrid
- diversity
- discovery
- topic_popularity

The default recommendation count is ten.

## Dynamic personalization

Declared research interests are vectorized independently.
Saved, selected and read publications provide positive signals.
Each publication is counted once in the active profile.

Views are recorded but do not contribute positive model signals.

Previously selected, saved or read publications are excluded
from recommendations while their activity statuses remain active.

The system adjusts model weights when certain model components
are unavailable. A historical popularity fallback is used
when no usable personalization signals are present.

## Explainability

Explanations are generated from actual model scores and evidence.
Weighted contributions are not calibrated probabilities.

The system provides lexical, semantic and collaborative evidence
and explains advanced ranking strategies when applicable.

## Running locally

After installing project dependencies, configuring .env and
generating the required dataset and ML artifacts:

```bash
docker compose up -d --wait
python -m alembic -c backend/alembic.ini upgrade head
python -m scripts.seed_database
python -m uvicorn backend.app.main:app --reload
```

Interactive API documentation:

http://127.0.0.1:8000/docs

## Testing

```bash
python -m pytest tests/ -q
```

The integration tests use transaction rollback to remove
temporary test accounts and activity records.

## API performance

```bash
python -m scripts.benchmark_backend
```

The benchmark measures warm sequential requests through
FastAPI TestClient, including database access, model scoring,
explanation generation and response serialization.

Results are written to:

artifacts/metrics/backend_api_benchmark.json

These measurements exclude real network latency and do not
establish concurrent server capacity. A separate load test
is required for scalability evaluation.

## Limitations

- Historical topic popularity is not a real temporal trend.
- Dynamic profile weights and ALS fold-in parameters require
  separate recommendation-quality evaluation.
- Software tests do not establish human-perceived explanation quality.
- Small co-selection counts are suppressed in API responses,
  but this is not a formal privacy guarantee.
- Public deployment requires additional security controls,
  including HTTPS, rate limiting and account recovery.
- Dataset and trained artifacts are generated locally.
