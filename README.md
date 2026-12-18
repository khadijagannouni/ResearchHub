
# ResearchHub

An intelligent scientific paper recommendation platform
using Machine Learning, Deep Learning, Explainable AI,
and Agentic AI.

## Project Objectives

- Personalized scientific paper recommendations
- Content-based filtering
- Collaborative filtering
- Hybrid recommendation system
- Research interest profiling
- Hierarchical research topic taxonomy
- Cold-start recommendations
- Research trend analysis
- Explainable recommendations
- Agentic AI research assistant

## Technology Stack

### Frontend
- React
- TypeScript
- Vite

### Backend
- Python 3.11
- FastAPI
- SQLAlchemy
- PostgreSQL
- Docker

### Machine Learning
- NumPy
- Pandas
- SciPy
- Scikit-learn
- TF-IDF (planned)
- KNN (planned)
- Matrix Factorization (planned)
- SciBERT (planned)

## Dataset

CiteULike-a

Source: https://github.com/js05212/citeulike-a

## Local Setup

### Python environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Dataset

```bash
git clone https://github.com/js05212/citeulike-a.git data/raw/citeulike-a
```

### Database

Copy `.env.example` to `.env` and configure
your local database password.

```bash
docker compose up -d
```

### Backend

```bash
python -m uvicorn backend.app.main:app --reload
```

### Frontend

```bash
cd frontend
npm ci
npm run dev
```

## Project Status

- [x] Development environment
- [x] Dataset acquisition
- [x] Backend initialization
- [x] Frontend initialization
- [x] Database configuration
- [ ] Exploratory data analysis
- [ ] Data preprocessing
- [ ] Content-based filtering
- [ ] Collaborative filtering
- [ ] Hybrid recommendations
- [ ] Advanced recommendation strategies
- [ ] Model evaluation
- [ ] Explainable AI
- [ ] Agentic AI
- [ ] Final user interface
- [ ] Testing and documentation

## Academic Project

ResearchHub is developed as an academic machine learning
project focused on intelligent scientific paper recommendations.
