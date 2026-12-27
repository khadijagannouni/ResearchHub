"""Compare quick evidence and synthesized research responses."""

from uuid import uuid4
from pathlib import Path

import json

from backend.app.db_session import SessionLocal

from backend.app.agent.tools import ResearchTools

from backend.app.agent.workflow import ResearchAgent


QUESTION = (
    "Find three publications about machine learning "
    "in the catalog. Give their titles and brief "
    "descriptions using available abstracts. "
    "Include a reference for each publication."
)


def run_public_tool(
    name,
    arguments,
):

    if name not in {
        "search_catalog",
        "get_publication",
    }:

        return {
            "status": "error",
            "error": "Public catalog tools only.",
        }

    with SessionLocal() as db:

        return ResearchTools(
            db,
            uuid4(),
        ).run(
            name,
            arguments,
        )


def main():

    agent = ResearchAgent(
        run_public_tool
    )

    results = {}

    for mode in [
        "evidence",
        "synthesis",
    ]:

        print(
            f"\nTESTING MODE: {mode.upper()}",
            flush=True,
        )

        result = agent.ask(
            QUESTION,
            response_mode=mode,
        )

        results[mode] = result

        print("\nANSWER")

        print(result["answer"])

        print("\nMETRICS")

        print(
            json.dumps(
                result["metrics"],
                indent=2,
            )
        )

        print(
            "\nStatus:",
            result["status"],
        )

        print(
            "Cited sources:",
            len(result["sources"]),
        )

    directory = Path("artifacts/agent")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "response_mode_comparison.json"

    path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nRESPONSE MODE COMPARISON")

    print("=" * 70)

    for mode, result in results.items():

        metrics = result["metrics"]

        print(
            f"\n{mode.upper()}"
        )

        print(
            "  Total response time: "
            f'{metrics["total_time_ms"] / 1000:.2f} s'
        )

        print(
            "  Language model time: "
            f'{metrics["model_time_ms"] / 1000:.2f} s'
        )

        print(
            "  Tool execution time: "
            f'{metrics["tool_time_ms"] / 1000:.2f} s'
        )

        print(
            "  Model calls:",
            metrics["model_calls"],
        )

        print(
            "  Citations:",
            len(result["sources"]),
        )

        print(
            "  Status:",
            result["status"],
        )

    quick = results["evidence"]

    synthesis = results["synthesis"]

    quick_ok = (
        quick["status"] == "evidence_only"
        and quick["metrics"]["model_calls"] == (
            0 if quick.get("routing") == "explicit_catalog" else 1
        )
        and len(quick["sources"]) == 3
        and any(
            step["tool"] == "search_catalog"
            and step["status"] == "ok"
            for step in quick["activity"]
        )
    )

    synthesis_ok = (
        synthesis["status"] == "completed"
        and len(synthesis["sources"]) == 3
        and any(
            step["tool"] == "search_catalog"
            and step["status"] == "ok"
            for step in synthesis["activity"]
        )
    )

    print(
        "\nQuick evidence mode:",
        "PASSED" if quick_ok else "NEEDS REVIEW",
    )

    print(
        "Research synthesis mode:",
        "PASSED" if synthesis_ok else "NEEDS REVIEW",
    )

    if (
        synthesis["status"] == "evidence_only"
        and synthesis["sources"]
    ):

        print(
            "Retrieved evidence was preserved "
            "despite incomplete synthesis."
        )

    print("\nResults saved:", path)

    if not quick_ok or not synthesis_ok:

        print(
            "\nLive model behavior needs review. "
            "See the recorded results."
        )

        raise SystemExit(1)

    print(
        "\nLIVE RESPONSE MODE VALIDATION COMPLETED"
    )


if __name__ == "__main__":

    main()
