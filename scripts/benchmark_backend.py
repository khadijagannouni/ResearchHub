"""Measure warm, sequential, in-process API performance."""

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import json
import platform

import numpy as np

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUESTS_PER_SCENARIO = 10

PASSWORD = "ResearchHub-benchmark-password-2026"


def create_researcher(client, interests, history):

    response = client.post(
        "/api/auth/register",
        json={
            "email": (
                f"benchmark-{uuid4().hex}@example.com"
            ),
            "full_name": "Benchmark Researcher",
            "password": PASSWORD
        }
    )

    response.raise_for_status()

    headers = {
        "Authorization": (
            f"Bearer {response.json()['access_token']}"
        )
    }

    response = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": interests,
            "skip": not interests
        }
    )

    response.raise_for_status()

    for paper_id in history:

        response = client.put(
            f"/api/library/{paper_id}",
            headers=headers,
            json={"selected": True}
        )

        response.raise_for_status()

    return headers


def measure(client, headers, scenario, strategy):

    params = {
        "strategy": strategy,
        "k": 10
    }

    # Untimed warm-up: exclude initial model loading.
    warmup = client.get(
        "/api/recommendations",
        headers=headers,
        params=params
    )

    warmup.raise_for_status()

    timings = []
    ml_timings = []
    payload_sizes = []

    for _ in range(REQUESTS_PER_SCENARIO):

        start = perf_counter()

        response = client.get(
            "/api/recommendations",
            headers=headers,
            params=params
        )

        elapsed = (perf_counter() - start) * 1000

        response.raise_for_status()

        result = response.json()

        assert result["recommendation_count"] == 10

        assert all(
            item["explanation"]["available"]
            for item in result["recommendations"]
        )

        timings.append(elapsed)

        ml_timings.append(
            result["total_time_ms"]
        )

        payload_sizes.append(
            len(response.content)
        )

    mean_ms = float(np.mean(timings))

    return {
        "scenario": scenario,
        "strategy": strategy,
        "requests": len(timings),
        "mean_api_ms": mean_ms,
        "median_api_ms": float(
            np.median(timings)
        ),
        "p95_api_ms": float(
            np.percentile(timings, 95)
        ),
        "min_api_ms": float(np.min(timings)),
        "max_api_ms": float(np.max(timings)),
        "mean_ml_and_explanation_ms": float(
            np.mean(ml_timings)
        ),
        "sequential_requests_per_second": (
            1000 / mean_ms
        ),
        "mean_response_kib": float(
            np.mean(payload_sizes) / 1024
        )
    }


def main():

    connection = engine.connect()
    transaction = connection.begin()

    def override_get_db():

        with Session(
            bind=connection,
            join_transaction_mode="create_savepoint",
            expire_on_commit=False
        ) as session:

            try:
                yield session

            except Exception:
                session.rollback()
                raise

    previous = app.dependency_overrides.copy()

    app.dependency_overrides[
        get_db
    ] = override_get_db

    results = []

    try:

        with TestClient(app) as client:

            fallback_headers = create_researcher(
                client,
                interests=[],
                history=[]
            )

            interest_headers = create_researcher(
                client,
                interests=[
                    "machine learning",
                    "neural networks"
                ],
                history=[]
            )

            active_headers = create_researcher(
                client,
                interests=[
                    "protein interactions",
                    "bioinformatics"
                ],
                history=[0, 4926, 9422]
            )

            scenarios = [
                (
                    "Cold-start fallback",
                    fallback_headers,
                    "optimized_hybrid"
                ),
                (
                    "Declared interests",
                    interest_headers,
                    "optimized_hybrid"
                )
            ]

            for strategy in [
                "optimized_hybrid",
                "diversity",
                "discovery",
                "topic_popularity"
            ]:

                scenarios.append((
                    "Active researcher",
                    active_headers,
                    strategy
                ))

            print("\nRESEARCHHUB API BENCHMARK")
            print("=" * 70)

            for scenario, headers, strategy in scenarios:

                result = measure(
                    client,
                    headers,
                    scenario,
                    strategy
                )

                results.append(result)

                print(
                    f"\n{scenario} | {strategy}"
                )

                print(
                    f"  Mean API latency: "
                    f"{result['mean_api_ms']:.2f} ms"
                )

                print(
                    f"  P95 API latency: "
                    f"{result['p95_api_ms']:.2f} ms"
                )

                print(
                    f"  ML + explanation: "
                    f"{result['mean_ml_and_explanation_ms']:.2f} ms"
                )

                print(
                    f"  Sequential request rate: "
                    f"{result['sequential_requests_per_second']:.2f} req/s"
                )

                print(
                    f"  Mean response size: "
                    f"{result['mean_response_kib']:.2f} KiB"
                )

    finally:

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)

        transaction.rollback()
        connection.close()

    report = {
        "measured_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "measurement_method": (
            "Warm sequential FastAPI TestClient requests "
            "with real PostgreSQL and trained ML artifacts"
        ),
        "network_latency_included": False,
        "concurrent_load_test": False,
        "test_split_accessed": False,
        "requests_per_scenario": REQUESTS_PER_SCENARIO,
        "total_measured_requests": sum(
            result["requests"]
            for result in results
        ),
        "results": results
    }

    output_path = (
        PROJECT_ROOT
        / "artifacts"
        / "metrics"
        / "backend_api_benchmark.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)

    print(
        "Total measured requests:",
        report["total_measured_requests"]
    )

    print(
        "Benchmark saved:",
        output_path.relative_to(PROJECT_ROOT)
    )

    print("Temporary researcher records rolled back.")
    print("Backend benchmark completed successfully.")


if __name__ == "__main__":
    main()
