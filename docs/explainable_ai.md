# ResearchHub — Explainable AI

## Overview

ResearchHub implements a rule-based explanation layer for scientific publication recommendations.

The system explains recommendations using TF-IDF keywords, SciBERT semantic similarities, item-based collaborative filtering, ALS latent factors, and weighted hybrid score decomposition.

Advanced explanations support diversity, research discovery, historical topic popularity, and cold-start recommendations.

## Evaluation Protocol

- Dataset: CiteULike-a
- Sample: 200 existing researchers
- Four history-size groups with 50 researchers each
- Random seed: 42
- Four personalized recommendation strategies
- Top-10 recommendations per request
- 800 recommendation requests
- 8,000 evaluated publication explanations
- Independent test interactions were not accessed.

## Evaluation Results

| Metric | Result |
|---|---:|
| Explanation coverage | 100.00% |
| Model-based coverage | 100.00% |
| Automated faithfulness checks | 100.00% |
| Ranking consistency | 100.00% |
| JSON compatibility | 100.00% |
| Mean generation time | 22.13 ms |
| P95 generation time | 26.23 ms |
| Edge-case tests | 9/9 |

## Strategy Comparison

| Strategy | Coverage (%) | Mean latency (ms) | P95 latency (ms) | Mean JSON size (KiB) |
|---|---:|---:|---:|---:|
| optimized_hybrid | 100.00 | 23.06 | 29.61 | 75.05 |
| diversity | 100.00 | 22.18 | 25.54 | 83.98 |
| discovery | 100.00 | 21.81 | 25.04 | 89.58 |
| topic_popularity | 100.00 | 21.47 | 25.73 | 89.28 |

## Limitations

- Automated checks do not establish human usefulness.
- Evaluation covers a sample of existing researchers.
- Hybrid scores are not calibrated probabilities.
- ALS latent factors have no assigned scientific meaning.
- Semantic similarities are supporting examples.
- Historical topic popularity is not a current trend.
- Notebook latency excludes database and network costs.
- Reference rankings share the trained hybrid scorer.
- Cold-start ranking integration requires further testing.
- Declared interests should be vectorized separately to avoid artificial cross-interest bigrams in production.

## Reproducibility

Run `notebooks/06_explainable_ai.ipynb` after generating the required model and advanced strategy artifacts in the preceding notebooks.

The notebook produces local evaluation CSV files, an explainability configuration, and structured JSON response examples.

## Integration Status

The experimental explainability layer is implemented and evaluated. Production Python modules, REST API integration, authentication, dynamic user profiles, and frontend rendering remain separate implementation tasks.
