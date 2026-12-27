"""Run Qwen3 with real ResearchHub publication evidence."""

from uuid import uuid4
from pathlib import Path

import json

from backend.app.db_session import SessionLocal

from backend.app.agent.tools import ResearchTools

from backend.app.agent.workflow import ResearchAgent


def main():

    def run_public_tool(name, arguments):

        if name not in {
            "search_catalog",
            "get_publication",
        }:

            return {
                "status": "error",
                "error": (
                    "This smoke test allows "
                    "public catalog tools only."
                ),
            }

        with SessionLocal() as db:

            tools = ResearchTools(
                db,
                uuid4(),
            )

            return tools.run(
                name,
                arguments,
            )

    agent = ResearchAgent(run_public_tool)

    question = (
        "Find three publications about machine learning "
        "in the catalog. Give their titles, a short "
        "description based on available abstracts, "
        "and a citation for each."
    )

    print("\nRESEARCHHUB AGENTIC WORKFLOW")

    print("=" * 70)

    print("\nQUESTION")

    print(question, flush=True)

    result = agent.ask(question)

    print("\nRESEARCH ACTIVITY")

    for step in result["activity"]:

        print(
            f'{step["tool"]}: '
            f'{step["status"]} '
            f'({step["duration_ms"]:.2f} ms)'
        )

    print("\nAGENT ANSWER")

    print(result["answer"])

    print("\nCITED PUBLICATIONS")

    for source in result["sources"]:

        print(
            f'[{source["reference"]}] '
            f'{source["title"]}'
        )

    print("\nWORKFLOW METRICS")

    print(
        json.dumps(
            result["metrics"],
            indent=2,
        )
    )

    print("\nResult status:", result["status"])

    directory = Path("artifacts/agent")

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "workflow_smoke_test.json"

    path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nResult saved:", path)

    if not any(
        item["tool"] == "search_catalog"
        and item["status"] == "ok"
        for item in result["activity"]
    ):

        raise SystemExit(
            "The agent did not successfully "
            "execute catalog search."
        )

    if len(result["sources"]) < 3:

        raise SystemExit(
            "The agent did not return three "
            "distinct cited publications."
        )

    if result["status"] != "completed":

        raise SystemExit(
            "Evidence retrieval succeeded, but "
            "answer synthesis requires refinement."
        )

    print("\nReal catalog tool execution: PASSED")

    print("Publication reference validation: PASSED")

    print("Answer synthesis smoke test: PASSED")

    print("=" * 70)

    print(
        "RESEARCHHUB LIVE AGENT VALIDATION COMPLETED"
    )


if __name__ == "__main__":

    main()
