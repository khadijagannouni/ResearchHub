#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

cd "$ROOT"

source .venv/bin/activate

export RESEARCHHUB_E2E_RUN_ID="$(
    python -c 'import uuid; print(uuid.uuid4().hex)'
)"


cleanup() {

    cd "$ROOT"

    python <<'PYTHON'
import os
import re

from sqlalchemy import delete
from sqlalchemy.orm import Session

from backend.app.database import engine
from backend.app.models import User

run_id = os.environ["RESEARCHHUB_E2E_RUN_ID"]

if not re.fullmatch(r"[a-f0-9]{32}", run_id):
    raise SystemExit("Invalid test run identifier.")

suffixes = [
    "journey",
    "taxonomy",
    "coldstart",
    "reading",
    "mobile",
]

emails = [
    f"e2e-{run_id}-{suffix}@example.com"
    for suffix in suffixes
]

with Session(engine) as db:

    result = db.execute(
        delete(User).where(
            User.email.in_(emails)
        )
    )

    db.commit()

    print(
        f"Cleaned up {result.rowcount} "
        "temporary browser test accounts."
    )
PYTHON
}


finish() {

    status=$?

    trap - EXIT

    cleanup_status=0

    cleanup || cleanup_status=$?

    if [ "$status" -ne 0 ]; then
        exit "$status"
    fi

    exit "$cleanup_status"
}

trap finish EXIT


echo "Checking backend server..."

curl --fail --silent --show-error \
    http://127.0.0.1:8000/api/health \
    > /dev/null

echo "Checking frontend server..."

curl --fail --silent --show-error \
    http://127.0.0.1:5173/ \
    > /dev/null


echo ""
echo "Running ResearchHub browser integration tests..."

cd "$ROOT/frontend"

npm run test:e2e

