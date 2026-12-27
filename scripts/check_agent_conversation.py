"""Test actual local conversation and scientific research."""

from pathlib import Path
from uuid import uuid4

import json

from backend.app.db_session import SessionLocal

from backend.app.agent.tools import ResearchTools
from backend.app.agent.workflow import ResearchAgent


def run_public_tool(name, arguments):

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


def display_result(result):

    print("\nANSWER")

    print(result["answer"])

    print("\nANSWER TYPE:", result["answer_kind"])

    print("STATUS:", result["status"])

    print("\nMETRICS")

    print(json.dumps(
        result["metrics"],
        indent=2,
    ))

    print("\nLIMITATIONS")

    for limitation in result["limitations"]:

        print("-", limitation)

    print("\nCITED SOURCES")

    for source in result["sources"]:

        print(
            source["reference"],
            source["title"],
        )


def main():

    agent = ResearchAgent(
        run_public_tool
    )

    results = {}
    checks = {}

    question = (
        "Explain overfitting in machine learning "
        "in two simple sentences."
    )

    print(
        "\nTEST 1: NORMAL CONVERSATION",
        flush=True,
    )

    general = agent.ask(
        question,
        response_mode="auto",
    )

    results["general"] = general

    display_result(general)

    checks["general"] = (
        general["status"] == "completed"
        and general["answer_kind"] == "general"
        and general["metrics"]["tool_calls"] == 0
    )

    print(
        "\nTEST 2: FOLLOW-UP CONVERSATION",
        flush=True,
    )

    if checks["general"]:

        followup = agent.ask(

            "Give me a simple real-life example of that.",

            response_mode="auto",

            history=[
                {
                    "role": "user",
                    "content": question,
                },
                {
                    "role": "assistant",
                    "content": general["answer"],
                },
            ],
        )

        results["followup"] = followup

        display_result(followup)

        checks["followup"] = (
            followup["status"] == "completed"
            and followup["answer_kind"] == "general"
            and followup["metrics"]["tool_calls"] == 0
        )

    else:

        checks["followup"] = False

        print(
            "Skipped because general conversation failed."
        )

    research_question = (
        "Find three publications about machine learning "
        "in the catalog. Give each title and one "
        "short abstract-based description with its "
        "publication reference."
    )

    print(
        "\nTEST 3: AUTOMATIC SCIENTIFIC RESEARCH",
        flush=True,
    )

    research = agent.ask(
        research_question,
        response_mode="auto",
    )

    results["research"] = research

    display_result(research)

    checks["research"] = (
        research["status"] == "completed"
        and research["answer_kind"] == "research"
        and len(research["sources"]) == 3
        and any(
            step["tool"] == "search_catalog"
            and step["status"] == "ok"
            for step in research["activity"]
        )
    )

    print(
        "\nTEST 4: QUICK EVIDENCE RETRIEVAL",
        flush=True,
    )

    quick = agent.ask(
        "Find three machine learning publications.",
        response_mode="evidence",
    )

    results["quick"] = quick

    display_result(quick)

    checks["quick"] = (
        quick["status"] == "evidence_only"
        and len(quick["sources"]) == 3
        and quick["metrics"]["model_calls"] == (
            0 if quick.get("routing") == "explicit_catalog" else 1
        )
        and any(
            step["tool"] == "search_catalog"
            and step["status"] == "ok"
            for step in quick["activity"]
        )
    )

    directory = Path("artifacts/agent")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "conversation_validation.json"

    path.write_text(
        json.dumps(
            {
                "checks": checks,
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nCONVERSATIONAL AI VALIDATION")

    print("=" * 65)

    for name, passed in checks.items():

        print(
            f"{name}: "
            + (
                "PASSED"
                if passed
                else "NEEDS REVIEW"
            )
        )

    print("\nResults saved:", path)

    if not all(checks.values()):

        raise SystemExit(
            "Some live model behaviors need review."
        )

    print(
        "\nRESEARCHHUB CONVERSATIONAL AI VALIDATION COMPLETED"
    )


if __name__ == "__main__":

    main()
