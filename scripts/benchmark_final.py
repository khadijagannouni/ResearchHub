from pathlib import Path
import time
import os
import subprocess
import resource
import sys

import numpy as np
import pandas as pd

from ml.artifact_loader import get_artifacts
from ml.recommendation.engine import get_recommendation_engine


OUT = Path("artifacts/final_evaluation")
OUT.mkdir(parents=True, exist_ok=True)


def memory_mib():
    rss = subprocess.check_output(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        text=True,
    )
    return int(rss.strip()) / 1024


def peak_memory_mib():
    value = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    return value / (
        1024 ** 2 if sys.platform == "darwin"
        else 1024
    )


before = memory_mib()

started = time.perf_counter()

artifacts = get_artifacts()
engine = get_recommendation_engine()

loading_seconds = time.perf_counter() - started

after = memory_mib()

rng = np.random.default_rng(42)

users = rng.choice(
    artifacts.n_users,
    size=500,
    replace=False,
)

strategies = [
    "optimized_hybrid",
    "diversity",
    "discovery",
    "topic_popularity",
]

performance = []

print("\nRECOMMENDATION PERFORMANCE")

for strategy in strategies:

    # Warm-up outside timed measurements.
    engine.recommend_existing_user_with_context(
        user_id=int(users[0]),
        strategy=strategy,
        k=10,
    )

    durations = []

    for user in users[:100]:

        start = time.perf_counter()

        response, _ = (
            engine.recommend_existing_user_with_context(
                user_id=int(user),
                strategy=strategy,
                k=10,
            )
        )

        durations.append(
            (time.perf_counter() - start) * 1000
        )

        assert len(response["recommendations"]) == 10

    performance.append({
        "Strategy": strategy,
        "Requests": len(durations),
        "Mean latency (ms)": np.mean(durations),
        "Median latency (ms)": np.median(durations),
        "P95 latency (ms)": np.percentile(durations, 95),
        "Sequential requests/s": (
            1000 * len(durations) / sum(durations)
        ),
        "Process RSS (MiB)": memory_mib(),
    })

    print(strategy, "completed", flush=True)

performance = pd.DataFrame(performance)

performance.to_csv(
    OUT / "performance_benchmark.csv",
    index=False,
)

print(performance.round(3).to_string(index=False))


# Fixed-catalog scalability benchmark.

scalability = []

for size in [50, 100, 250, 500]:

    start = time.perf_counter()

    for user in users[:size]:

        engine.recommend_existing_user_with_context(
            user_id=int(user),
            strategy="optimized_hybrid",
            k=10,
        )

    elapsed = time.perf_counter() - start

    scalability.append({
        "Requests": size,
        "Total time (s)": elapsed,
        "Mean latency (ms)": elapsed * 1000 / size,
        "Sequential requests/s": size / elapsed,
        "Process RSS (MiB)": memory_mib(),
    })

scalability = pd.DataFrame(scalability)

scalability.to_csv(
    OUT / "scalability_benchmark.csv",
    index=False,
)

print("\nSCALABILITY")
print(scalability.round(3).to_string(index=False))


memory = pd.DataFrame([{
    "Artifact loading time (s)": loading_seconds,
    "RSS before loading (MiB)": before,
    "RSS after loading (MiB)": after,
    "RSS increase (MiB)": after - before,
    "Peak process RSS (MiB)": peak_memory_mib(),
}])

memory.to_csv(
    OUT / "memory_benchmark.csv",
    index=False,
)

print("\nMEMORY")
print(memory.round(3).to_string(index=False))

print("\nRESEARCHHUB PERFORMANCE BENCHMARK COMPLETED")
