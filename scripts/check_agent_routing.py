"""Retest the live publication search and synthesis paths."""

import json

from pathlib import Path
from uuid import uuid4

from backend.app.db_session import SessionLocal
from backend.app.agent.tools import ResearchTools
from backend.app.agent.workflow import ResearchAgent


def run_tool(name, arguments):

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

    agent = ResearchAgent(run_tool)

    results = {}

    question = (
        "Find three publications about machine learning "
        "in the catalog. Give each title and one short "
        "abstract-based description with its "
        "publication reference."
    )

    for mode in ["evidence", "auto"]:

        print(
            f"\nTESTING {mode.upper()} MODE",
            flush=True,
        )

        result = agent.ask(
            question,
            response_mode=mode,
        )

        results[mode] = result

        print("\nANSWER")
        print(result["answer"])

        print("\nROUTING:", result["routing"])
        print("STATUS:", result["status"])

        print("\nMETRICS")

        print(json.dumps(
            result["metrics"],
            indent=2,
        ))

        print("\nLIMITATIONS")

        for item in result["limitations"]:

            print("-", item)

        print("\nCITED SOURCES")

        for source in result["sources"]:

            print(
                source["reference"],
                source["title"],
            )

    quick = results["evidence"]

    research = results["auto"]

    quick_ok = (
        quick["routing"] == "explicit_catalog"
        and quick["status"] == "evidence_only"
        and quick["metrics"]["model_calls"] == 0
        and len(quick["sources"]) == 3
    )

    research_ok = (
        research["routing"] == "explicit_catalog"
        and research["status"] == "completed"
        and research["answer_kind"] == "research"
        and research["metrics"]["model_calls"] == 1
        and len(research["sources"]) == 3
    )

    directory = Path("artifacts/agent")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "routing_validation.json"

    path.write_text(
        json.dumps(
            {
                "quick_passed": quick_ok,
                "research_passed": research_ok,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nFINAL VALIDATION")

    print("=" * 65)

    print(
        "Direct evidence retrieval:",
        "PASSED" if quick_ok else "NEEDS REVIEW",
    )

    print(
        "Automatic research synthesis:",
        "PASSED" if research_ok else "NEEDS REVIEW",
    )

    print("\nResults saved:", path)

    if not quick_ok or not research_ok:

        raise SystemExit(
            "Live response quality requires further review."
        )

    print("\nRESEARCHHUB ROUTING VALIDATION COMPLETED")


if __name__ == "__main__":

    main()
