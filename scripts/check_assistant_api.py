"""Test the authenticated API with real local inference."""

from pathlib import Path
from uuid import UUID, uuid4

import json

from fastapi.testclient import TestClient

from sqlalchemy import delete

from backend.app.main import app
from backend.app.db_session import SessionLocal
from backend.app.models import User


def main():

    user_id = None

    results = {}

    checks = {}

    with TestClient(app) as client:

        try:

            registration = client.post(
                "/api/auth/register",
                json={
                    "email": (
                        f"assistant-live-{uuid4().hex}"
                        "@example.com"
                    ),
                    "full_name": "Assistant Live Test",
                    "password": (
                        "ResearchHub-live-test-2026!"
                    ),
                },
            )

            registration.raise_for_status()

            auth = registration.json()

            user_id = UUID(
                auth["user"]["id"]
            )

            headers = {
                "Authorization": (
                    "Bearer "
                    + auth["access_token"]
                ),
            }

            print(
                "\nAuthenticated test researcher created.",
                flush=True,
            )

            def ask(name, payload):

                print(
                    "\nTEST:",
                    name,
                    flush=True,
                )

                response = client.post(
                    "/api/assistant/chat",
                    headers=headers,
                    json=payload,
                )

                response.raise_for_status()

                result = response.json()

                results[name] = result

                print(result["answer"])

                print(
                    "\nAnswer type:",
                    result["answer_kind"],
                )

                print(
                    "Status:",
                    result["status"],
                )

                print(
                    "Time:",
                    round(
                        result["metrics"][
                            "total_time_ms"
                        ] / 1000,
                        2,
                    ),
                    "seconds",
                )

                return result

            general = ask(
                "general_conversation",
                {
                    "question": (
                        "Explain overfitting in "
                        "one simple sentence."
                    ),
                },
            )

            checks["general_conversation"] = (
                general["status"] == "completed"
                and general["answer_kind"] == "general"
                and general["metrics"]["tool_calls"] == 0
            )

            if checks["general_conversation"]:

                followup = ask(
                    "follow_up",
                    {
                        "question": (
                            "Give a simple real-life "
                            "example of that."
                        ),
                        "conversation_id": general[
                            "conversation_id"
                        ],
                    },
                )

                checks["follow_up"] = (
                    followup["status"] == "completed"
                    and followup["answer_kind"] == "general"
                    and followup["conversation_id"]
                        == general["conversation_id"]
                )

            else:

                checks["follow_up"] = False

            research = ask(
                "quick_research",
                {
                    "question": (
                        "Find three papers about "
                        "machine learning."
                    ),
                    "response_mode": "evidence",
                },
            )

            checks["quick_research"] = (
                research["status"] == "evidence_only"
                and len(research["sources"]) == 3
                and research["metrics"]["model_calls"] == 0
            )

            reset = client.delete(
                "/api/assistant/conversations/"
                + general["conversation_id"],
                headers=headers,
            )

            checks["conversation_reset"] = (
                reset.status_code == 204
            )

            client.delete(
                "/api/assistant/conversations/"
                + research["conversation_id"],
                headers=headers,
            )

            directory = Path(
                "artifacts/agent"
            )

            directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            path = directory / "assistant_api_validation.json"

            # No credentials or access tokens are saved.

            for result in results.values():

                result.pop(
                    "conversation_id",
                    None,
                )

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

            print("\nASSISTANT API VALIDATION")

            print("=" * 65)

            for name, passed in checks.items():

                print(
                    name + ": "
                    + (
                        "PASSED"
                        if passed
                        else "NEEDS REVIEW"
                    )
                )

            print("\nResults saved:", path)

            if not all(checks.values()):

                raise SystemExit(
                    "Some live API checks need review."
                )

            print(
                "\nLIVE ASSISTANT API VALIDATION COMPLETED"
            )

        finally:

            if user_id is not None:

                with SessionLocal() as db:

                    db.execute(
                        delete(User).where(
                            User.id == user_id
                        )
                    )

                    db.commit()

                print(
                    "Temporary test researcher removed."
                )


if __name__ == "__main__":

    main()
