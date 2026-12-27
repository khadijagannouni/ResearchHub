# ResearchHub — Final experimental results

## Dataset

- Researchers: 5,551
- Publications: 16,980
- Total interactions: 204,986
- Training interactions: 168,332
- Validation interactions: 18,327
- Test interactions: 18,327
- Recommendation cutoff: K = 10

## Evaluation protocol

All trained models and selected hyperparameters
were frozen before final test evaluation.

All ten validation NDCG reproducibility checks passed.
Training, validation and test interaction splits
were verified to be pairwise disjoint.

Training-seen publications were excluded from
recommendation lists.

## Main findings

- Optimized hybrid test NDCG@10: 0.155936.
- Strongest individual model, Item-KNN: 0.126211.
- Relative optimized hybrid improvement: 23.55%.
- Diversity-aware hybrid test NDCG@10: 0.156343.
- Diversity-aware hybrid catalog coverage: 66.81%.
- Discovery strategy improved novelty relative
  to the optimized hybrid.

The default configuration remains the one selected
using validation data. No test-based tuning was performed.

The small difference between the diversity-aware and
optimized hybrid test results has not been established
as statistically significant.

## Computational performance

- Optimized hybrid mean latency: 14.727 ms.
- Optimized hybrid P95 latency: 25.670 ms.
- 500 sequential requests: 5.297 seconds.
- Artifact loading time: 1.464 seconds.
- Peak benchmark process RSS: 312.375 MiB.

## Limitations

The dataset lacks reliable interaction timestamps.

Historical topic popularity is not a measurement
of contemporary research trends.

Missing interactions are not confirmed negatives.

Performance measurements cover sequential recommendation
requests at a fixed catalog size, not concurrent traffic
or increasing dataset sizes.

Memory measurements exclude the full web application
and the local conversational language model.

## Reproduction

From the project root, with the existing Python
environment and trained artifacts available:

    python -m scripts.evaluate_final
    python -m scripts.benchmark_final

The CSV files and figures in this directory preserve
the recorded experimental results.
