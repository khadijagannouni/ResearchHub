# ResearchHub

### Intelligent Scientific Paper Recommendation System

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-4169E1?logo=postgresql&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Hybrid-426B54)
![Tests](https://img.shields.io/badge/Automated%20Tests-246%20passed-426B54)

ResearchHub is an intelligent academic publication discovery
platform that combines Machine Learning, Deep Learning,
Explainable AI and Agentic AI to deliver personalized,
diverse and transparent scientific paper recommendations.

The platform learns researchers' preferences from their
declared interests and publication histories, helping them
discover relevant research and explore new scientific topics.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [System Architecture](#system-architecture)
- [Recommendation Methodology](#recommendation-methodology)
- [Advanced Recommendation Strategies](#advanced-recommendation-strategies)
- [Explainable AI](#explainable-ai)
- [Agentic AI Research Assistant](#agentic-ai-research-assistant)
- [Experimental Results](#experimental-results)
- [Computational Performance](#computational-performance)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation and Setup](#installation-and-setup)
- [Reproducing Experiments](#reproducing-experiments)
- [Testing](#testing)
- [Limitations and Future Work](#limitations-and-future-work)
- [References](#references)

---

## Project Overview

The increasing volume of scientific literature makes it
difficult for researchers to identify publications that
match their specific research interests.

ResearchHub addresses this problem through a hybrid
recommendation architecture that combines publication
content, semantic representations and collaborative
interaction patterns.

### Project Objectives

- Generate personalized Top-10 scientific paper recommendations.
- Compare content-based, collaborative and hybrid approaches.
- Learn researcher preferences from publication interactions.
- Support new researchers with limited or no reading history.
- Encourage research discovery and recommendation diversity.
- Explain the evidence behind each recommendation.
- Evaluate recommendation quality and computational performance.
- Integrate the recommendation engine into a functional web platform.

## Key Features

| Module | Functionality |
|---|---|
| Researcher accounts | Registration, authentication and profile management |
| Research interests | Personalized interests and dynamic preference profiling |
| Publication discovery | Search, browse and filter scientific publications |
| Personal library | Save, select and mark publications as read |
| Recommendations | Personalized Top-10 publication rankings |
| Research taxonomy | Interactive hierarchical topic exploration |
| Explainable AI | Human-readable reasons and numerical model contributions |
| Advanced strategies | Diversity, discovery and historical topic popularity |
| Cold-start handling | Interest-based onboarding and popularity fallback |
| Publication access | External article links and eligible licensed full-text reading |
| ResearchHub AI | Local conversational and scientific research assistant |

## Dataset

ResearchHub uses the **CiteULike-a** academic recommendation dataset.

Dataset source: [CiteULike-a](https://github.com/js05212/citeulike-a)

| Dataset characteristic | Value |
|---|---:|
| Researchers | 5,551 |
| Scientific publications | 16,980 |
| User-paper interactions | 204,986 |
| Training interactions | 168,332 |
| Validation interactions | 18,327 |
| Test interactions | 18,327 |
| Research domains | 6 |
| Research topics | 33 |

Available publication information includes titles, abstracts,
research tags and researcher-publication interactions.

### Data Preparation

The preprocessing pipeline includes:

- Exploratory data analysis.
- Data quality inspection and text preparation.
- Sparse user-item interaction matrix construction.
- Publication feature extraction.
- Research taxonomy construction.
- Per-user training, validation and test splitting.

The dataset does not provide reliable interaction timestamps.
Consequently, a per-user holdout evaluation is used instead
of a chronological split.

## System Architecture

```mermaid
flowchart TD
    U[Researcher] --> F[React and TypeScript Frontend]
    F --> B[FastAPI Backend]

    B --> DB[(PostgreSQL)]
    B --> P[Research Interest Profiling]
    P --> R[Recommendation Engine]

    D[CiteULike-a Dataset] --> E[Preprocessing and Feature Engineering]
    E --> T[TF-IDF]
    E --> K[Item-KNN]
    E --> A[ALS Matrix Factorization]
    E --> S[SciBERT Embeddings]

    T --> R
    K --> R
    A --> R
    S --> R

    R --> H[Weighted Hybrid Ranking]
    H --> ADV[Advanced Recommendation Strategies]
    ADV --> X[Rule-Based Explainable AI]
    X --> B

    B --> AI[LangGraph Research Assistant]
    AI --> L[Local Ollama Language Model]
    AI --> R
    AI --> DB
```

The offline ML pipeline generates trained model artifacts,
publication representations and evaluation results.

The online application reuses those artifacts to generate
recommendations for authenticated researchers without
retraining the underlying models for every request.

## Recommendation Methodology

### 1. Popularity Baseline

Ranks eligible publications according to their frequency
in the training interaction matrix.

### 2. TF-IDF Content-Based Filtering

Represents scientific publications through sparse textual
features and recommends papers according to similarity
with the researcher's content profile.

### 3. Item-Based K-Nearest Neighbors

Uses collaborative interaction patterns to identify
publications frequently associated with similar researcher
preferences.

### 4. ALS Matrix Factorization

Applies Alternating Least Squares to implicit interaction
data to learn latent researcher and publication factors.

### 5. SciBERT Semantic Recommendations

Uses pretrained SciBERT Transformer representations to
capture contextual relationships in scientific text.

Publication embeddings are generated through mean pooling
and normalization. Researcher representations are derived
from their publication histories.

SciBERT is used as a pretrained feature extractor rather
than being fine-tuned on held-out interactions.

### 6. Hybrid Recommendation

Combines normalized content-based, collaborative and
semantic scores.

The optimized hybrid weights were selected using
validation NDCG@10.

| Model component | Weight |
|---|---:|
| TF-IDF | 15% |
| Item-KNN | 35% |
| ALS | 45% |
| SciBERT | 5% |

The engine excludes training-seen publications during
offline evaluation and actively saved, selected or read
publications during application recommendation.

Model weights are adjusted when certain components are
unavailable for a new application researcher.

## Advanced Recommendation Strategies

| Strategy | Objective | Approach |
|---|---|---|
| Optimized hybrid | Personalized relevance | Weighted model combination |
| Diversity-aware | Reduce redundant recommendations | Maximal Marginal Relevance |
| Discovery-oriented | Explore unfamiliar research areas | Novelty and topic exploration bonuses |
| Topic popularity | Discover historically popular research topics | Training-interaction-based topic popularity |
| Cold-start | Support new researchers | Declared interests and popularity fallback |

### Research Taxonomy

A hierarchical research taxonomy organizes available
publications into six research domains and 33 topics.

The taxonomy supports publication browsing, topic
exploration and advanced recommendation strategies.

Historical topic popularity is used as an alternative
to temporal trend forecasting because reliable timestamps
are unavailable.

It must not be interpreted as a measurement of current
or emerging research trends.

## Explainable AI

ResearchHub generates recommendation explanations from
actual model scores and identifiable evidence.

Explanations include:

- Relevant overlapping keywords.
- Semantic similarities with previous publications.
- Collaborative recommendation evidence.
- Latent-factor model contributions.
- Research topic associations.
- Advanced strategy relevance and exploration evidence.

The interface presents numerical model contributions
alongside human-readable explanations.

Contribution percentages describe the weighted ranking
score. They are not calibrated relevance probabilities
or causal importance estimates.

## Agentic AI Research Assistant

ResearchHub includes an authenticated conversational
assistant built using LangGraph and Ollama.

**Local language model:** Qwen3-4B-Instruct.

The assistant supports:

- General-purpose questions and explanations.
- Context-aware follow-up conversations.
- Scientific publication search and retrieval.
- Personalized publication recommendations.
- Recommendation explanations.
- Abstract-based scientific summaries.
- Eligible licensed full-text retrieval.
- Clickable internal publication references.
- Research tool execution summaries.

The assistant automatically selects research tools when
needed and distinguishes general model knowledge from
retrieved publication evidence.

Conversation context is temporary and account-isolated.
Evidence-only responses are available when scientific
synthesis cannot be completed reliably.

The assistant complements the recommendation system;
it does not replace the independently evaluated ML models.

## Experimental Results

### Evaluation Protocol

- Fixed per-user training, validation and test partitions.
- Consistent recommendation cutoff of K = 10.
- Binary relevance based on recorded interactions.
- Exclusion of training-seen publications.
- Hyperparameter selection using validation data only.
- Frozen model configurations during final testing.
- All ten validation NDCG reproducibility checks passed.
- Pairwise disjoint interaction splits verified.

### Final Held-Out Test Results

All ten approaches were evaluated across 5,551 researchers.

| Model | Precision@10 | Recall@10 | NDCG@10 | MAP@10 | MRR@10 |
|---|---:|---:|---:|---:|---:|
| Popularity | 0.003747 | 0.012968 | 0.009015 | 0.005018 | 0.013951 |
| TF-IDF | 0.028283 | 0.123957 | 0.080246 | 0.051026 | 0.093620 |
| Item-KNN | 0.047739 | 0.173723 | 0.126211 | 0.085507 | 0.154498 |
| ALS | 0.041704 | 0.156982 | 0.108792 | 0.069759 | 0.135762 |
| SciBERT | 0.012809 | 0.056947 | 0.035686 | 0.021925 | 0.042878 |
| Equal-weight hybrid | 0.056692 | **0.217454** | 0.153756 | 0.103091 | 0.185953 |
| Optimized hybrid | 0.057629 | 0.214262 | 0.155936 | 0.106507 | 0.189895 |
| Diversity-aware | **0.058314** | 0.214208 | **0.156343** | **0.106602** | **0.190348** |
| Discovery-oriented | 0.055630 | 0.205167 | 0.149909 | 0.102090 | 0.184483 |
| Topic popularity | 0.057197 | 0.212045 | 0.153995 | 0.104418 | 0.188090 |

### Validation versus Test Performance

![Validation and test NDCG comparison](docs/results/ndcg_comparison.png)

### Precision and Recall

![Precision and recall comparison](docs/results/precision_recall.png)

### Beyond-Accuracy Evaluation

| Strategy | NDCG@10 | Intra-list Diversity | Novelty | Coverage |
|---|---:|---:|---:|---:|
| Optimized hybrid | 0.155936 | 0.925596 | 8.618085 | 64.65% |
| Diversity-aware | 0.156343 | 0.943978 | 8.615903 | 66.81% |
| Discovery-oriented | 0.149909 | 0.927904 | 8.767350 | 65.80% |
| Topic popularity | 0.153995 | 0.926130 | 8.563209 | 62.82% |

![Catalog coverage comparison](docs/results/catalog_coverage.png)

### Main Findings

- The optimized hybrid improves test NDCG@10 by approximately
  **23.55%** compared with the strongest individual model, Item-KNN.
- The optimized hybrid retains approximately 98.13% of its
  validation NDCG on the independent test set.
- Diversity-aware ranking achieves the highest observed test
  NDCG and catalog coverage among the evaluated approaches.
- Discovery-oriented ranking improves novelty relative to
  the optimized hybrid.
- Collaborative models provide stronger individual ranking
  performance than the content-only models on this dataset.

The optimized hybrid remains the default configuration
selected during validation.

The small test performance difference between the optimized
and diversity-aware hybrid has not been established as
statistically significant.

Complete results: [Experimental results](docs/results/)

## Computational Performance

Benchmarks were conducted locally on an Apple Silicon
MacBook Air with 8 GB RAM.

| Strategy | Mean latency | P95 latency | Sequential requests/s |
|---|---:|---:|---:|
| Optimized hybrid | 14.727 ms | 25.670 ms | 67.905 |
| Diversity | 13.734 ms | 21.264 ms | 72.814 |
| Discovery | 10.916 ms | 13.332 ms | 91.612 |
| Topic popularity | 10.672 ms | 11.777 ms | 93.701 |

Additional benchmark findings:

- Artifact loading time: 1.464 seconds.
- Peak benchmark process memory: 312.375 MiB.
- Processing 500 sequential recommendations: 5.297 seconds.
- Approximately 94.4 recommendations per second in that
  500-request workload.

These measurements cover the recommendation engine at
a fixed catalog size. They do not represent concurrent
API capacity, larger-dataset scalability, browser latency
or language-model generation performance.

Separate backend API and explainability benchmarks are
available through the repository's evaluation scripts.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite, CSS |
| Backend | Python 3.11, FastAPI |
| Database | PostgreSQL, SQLAlchemy, Alembic |
| Infrastructure | Docker Compose |
| Data science | NumPy, Pandas, SciPy |
| Machine learning | Scikit-learn, implicit |
| Deep learning | PyTorch, Hugging Face Transformers, SciBERT |
| Research taxonomy | NetworkX |
| AI assistant | LangGraph, Ollama, Qwen3-4B-Instruct |
| Visualization | Matplotlib, Seaborn |
| Testing | Pytest, Playwright |
| Version control | Git, GitHub |

## Repository Structure

```text
ResearchHub/
├── backend/
│   ├── app/
│   │   ├── agent/
│   │   ├── assistant.py
│   │   └── main.py
│   └── alembic.ini
├── frontend/
│   └── src/
├── ml/
│   ├── artifact_loader.py
│   ├── recommendation/
│   └── explainability/
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_classical_recommendation_models.ipynb
│   ├── 03_deep_learning_recommendation.ipynb
│   ├── 04_hybrid_recommendation.ipynb
│   ├── 05_advanced_recommendation_strategies.ipynb
│   └── 06_explainable_ai.ipynb
├── scripts/
│   ├── seed_database.py
│   ├── evaluate_final.py
│   └── benchmark_final.py
├── tests/
├── docs/
│   └── results/
├── .env.example
├── docker-compose.yml
├── requirements.txt
├── requirements-agent.txt
└── README.md
```

The `data/` and `artifacts/` directories are generated
locally and are excluded from version control.

## Installation and Setup

### Prerequisites

- Git
- Python 3.11
- Node.js 22.12+ and npm
- Docker with Docker Compose
- Ollama, for the research assistant
- Sufficient local storage for the dataset and models

Development and evaluation were performed on macOS.
Other operating systems may require environment-specific
adjustments.

### 1. Clone the Repository

```bash
git clone https://github.com/khadijagannouni/ResearchHub.git
cd ResearchHub
```

### 2. Create the Python Environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-agent.txt
```

### 3. Download the Dataset

```bash
mkdir -p data/raw

git clone https://github.com/js05212/citeulike-a.git \
    data/raw/citeulike-a
```

### 4. Generate ML Artifacts

If the processed dataset and trained model artifacts
are not already available, open Jupyter:

```bash
python -m jupyter lab
```

Execute the notebooks in numerical order from 01 to 06
using the project Python environment.

These notebooks cover preprocessing, classical models,
SciBERT embedding generation, hybrid optimization,
advanced strategies and explainability evaluation.

The SciBERT notebook requires an initial download of
the pretrained scientific language model.

The generated data and model artifacts are required
before starting the application.

### 5. Configure PostgreSQL

Create the local environment configuration:

```bash
cp .env.example .env
```

Set an appropriate local PostgreSQL password in `.env`.

Start Docker Desktop or the Docker service, then run:

```bash
docker compose up -d --wait

python -m alembic -c backend/alembic.ini upgrade head

python -m scripts.seed_database
```

The seeding script loads the processed publication catalog
and taxonomy associations into PostgreSQL.

Do not commit `.env` or local credentials.

### 6. Configure the Local AI Assistant

Install Ollama from [ollama.com](https://ollama.com/).

Ensure the Ollama service is running, then download the
instruction-tuned model:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

If Ollama is not already running, start it in a separate
terminal:

```bash
ollama serve
```

The assistant communicates with Ollama locally on port 11434.
No paid external language-model API is required.

### 7. Start the Backend

From the project root:

```bash
source .venv/bin/activate

python -m uvicorn backend.app.main:app --reload
```

Backend: http://127.0.0.1:8000

API documentation: http://127.0.0.1:8000/docs

### 8. Start the Frontend

In another terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open **http://127.0.0.1:5173/** in your browser.

Register a researcher account, select research interests
and explore your personalized recommendations.

## Reproducing Experiments

After generating the required dataset and model artifacts,
run the following commands from the project root:

```bash
source .venv/bin/activate

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

python -m scripts.evaluate_final
python -m scripts.benchmark_final
```

Generated results are stored in:

```text
artifacts/final_evaluation/
```

The recorded aggregate results and comparison figures
are included in [docs/results/](docs/results/).

The test evaluation uses frozen model configurations.
Test results must not be used to tune the models.

## Testing

The recorded final regression suite contains:

| Test category | Result |
|---|---:|
| Python unit and integration tests | 240 passed |
| Browser integration tests | 6 passed |
| Total automated regression tests | 246 passed |

Separate live smoke tests validate local language-model
generation, research tool selection, conversation context
and authenticated assistant API integration.

### Python Tests

With PostgreSQL running and the database and artifacts
prepared:

```bash
source .venv/bin/activate
python -m pytest tests/ -q
```

### Browser Tests

Install the Playwright browser:

```bash
cd frontend
npx playwright install chromium
cd ..
```

With the backend and frontend running:

```bash
bash scripts/test_frontend.sh
```

### Frontend Production Build

```bash
cd frontend
npm run build
```

### Live Assistant Validation

With Ollama and PostgreSQL running:

```bash
python -m scripts.check_agent_llm
python -m scripts.check_agent_conversation
python -m scripts.check_assistant_api
```

Live model outputs and response times may vary.

## Documentation

- [Backend architecture and API](docs/backend_api.md)
- [Explainable AI methodology](docs/explainable_ai.md)
- [Publication access and full-text retrieval](docs/publication_access.md)
- [Agentic AI research assistant](docs/research_agent.md)
- [Final experimental results](docs/results/README.md)

## Limitations and Future Work

ResearchHub is an academic research prototype.

Current limitations include:

- The dataset lacks reliable temporal interaction information.
- Historical topic popularity does not measure current trends.
- Unobserved interactions are not confirmed negative preferences.
- Tag-based taxonomy coverage is incomplete.
- Dynamic new-user personalization requires further independent
  recommendation-quality evaluation.
- Rule-based explanations have not undergone a formal user study.
- Local language-model answers may contain inaccuracies.
- Citation validation does not establish factual correctness.
- Assistant conversations are temporary and not persistently stored.
- Dataset-size scalability and concurrent production load
  have not been fully evaluated.
- Public deployment requires additional security and operational
  safeguards.

Potential future work includes timestamped publication data,
temporal trend forecasting, larger-scale evaluation,
human-centered explainability studies and improved
conversational grounding.

## References

### Dataset and Recommendation Methods

- [CiteULike-a Dataset](https://github.com/js05212/citeulike-a)
- Wang and Blei (2011). Collaborative Topic Modeling for
  Recommending Scientific Articles.
- Hu, Koren and Volinsky (2008). Collaborative Filtering
  for Implicit Feedback Datasets.
- Carbonell and Goldstein (1998). The Use of MMR,
  Diversity-Based Reranking for Reordering Documents
  and Producing Summaries.
- Devlin et al. (2019).
  [BERT: Pre-training of Deep Bidirectional Transformers
  for Language Understanding](https://arxiv.org/abs/1810.04805).
- Beltagy, Lo and Cohan (2019).
  [SciBERT: A Pretrained Language Model for Scientific Text](https://arxiv.org/abs/1903.10676).

### Libraries and Models

- [Scikit-learn](https://scikit-learn.org/)
- [implicit](https://github.com/benfred/implicit)
- [PyTorch](https://pytorch.org/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [SciBERT Model](https://huggingface.co/allenai/scibert_scivocab_uncased)
- [Qwen3-4B-Instruct](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [LangGraph](https://github.com/langchain-ai/langgraph)
- [Ollama](https://ollama.com/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [PostgreSQL](https://www.postgresql.org/)

## Academic Project

ResearchHub was developed as an academic Machine Learning
and Deep Learning project during the 2026–2027 academic year.

The project demonstrates the complete development lifecycle
of an intelligent recommendation system, from dataset
preparation and model experimentation to explainability,
system integration and independent held-out evaluation.

---

<p align="center">
  <strong>ResearchHub</strong><br>
  Discover relevant research. Explore new perspectives.<br>
  Understand every recommendation.
</p>
