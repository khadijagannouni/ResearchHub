"""Authenticated ResearchHub conversational assistant API."""

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from typing import Literal
from uuid import UUID, uuid4

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import SessionLocal, get_db
from backend.app.models import User

from backend.app.agent.tools import ResearchTools
from backend.app.agent.workflow import ResearchAgent


router = APIRouter(
    prefix="/api/assistant",
    tags=["Research assistant"],
)

logger = logging.getLogger(__name__)

MAX_CONVERSATIONS = 64

MAX_CONVERSATIONS_PER_USER = 8

CONVERSATION_TTL_SECONDS = 7200

MAX_HISTORY_MESSAGES = 4

MAX_HISTORY_MESSAGE_CHARS = 900


# One active assistant request per backend process.
# This limits competing inference on the local Mac.

assistant_lock = Lock()


@dataclass
class Conversation:

    history: list[dict[str, str]]

    updated_at: float


# Conversation identities are always scoped to the
# authenticated user's UUID.

conversations: OrderedDict[
    tuple[UUID, UUID],
    Conversation
] = OrderedDict()


class AssistantRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=1500,
    )

    response_mode: Literal[
        "auto",
        "synthesis",
        "evidence",
    ] = "auto"

    conversation_id: UUID | None = None


def remove_expired_conversations():

    now = time.monotonic()

    expired = [
        key
        for key, conversation in conversations.items()
        if (
            now - conversation.updated_at
            >= CONVERSATION_TTL_SECONDS
        )
    ]

    for key in expired:
        conversations.pop(key, None)


def save_conversation(
    owner_id,
    conversation_id,
    history,
):

    key = (owner_id, conversation_id)

    conversations.pop(key, None)

    owned = [
        item
        for item in conversations
        if item[0] == owner_id
    ]

    while len(owned) >= MAX_CONVERSATIONS_PER_USER:

        oldest = owned.pop(0)

        conversations.pop(oldest, None)

    while len(conversations) >= MAX_CONVERSATIONS:

        conversations.popitem(last=False)

    conversations[key] = Conversation(
        history=history[-MAX_HISTORY_MESSAGES:],
        updated_at=time.monotonic(),
    )


def public_model_evidence(evidence):

    if not isinstance(evidence, dict):
        return evidence

    contributions = evidence.get(
        "model_contributions",
        [],
    )

    # Preserve actual numerical model contributions.
    # Do not expose raw collaborative reason text or
    # small co-selection counts through this endpoint.

    return {
        **evidence,

        "reasons": [],

        "summary": (
            "The model contribution breakdown reports "
            "the components of the weighted "
            "recommendation score."
            if contributions
            else
            "No model contribution breakdown "
            "was provided for this result."
        ),
    }


def sanitize_tool_evidence(result):

    if result.get("status") != "ok":
        return result

    name = result.get("tool")

    data = result.get("data", {})

    if name == "recommend_publications":

        for item in data.get("recommendations", []):

            if "recommendation_evidence" in item:

                item["recommendation_evidence"] = (
                    public_model_evidence(
                        item["recommendation_evidence"]
                    )
                )

    elif name == "explain_recommendation":

        if "evidence" in data:

            data["evidence"] = public_model_evidence(
                data["evidence"]
            )

    return result


def _run_agent(
    user_id,
    question,
    response_mode,
    history,
):

    def run_tool(name, arguments):

        # Each tool gets its own short-lived database
        # session. No session is shared between users.

        with SessionLocal() as db:

            user = db.get(
                User,
                user_id,
            )

            if user is None:

                return {
                    "status": "error",
                    "error": "Researcher account unavailable.",
                }

            if name in {
                "recommend_publications",
                "explain_recommendation",
            }:

                if user.onboarding_completed_at is None:

                    return {
                        "status": "error",
                        "error": (
                            "Complete or skip researcher "
                            "onboarding before requesting "
                            "personalized recommendations."
                        ),
                    }

            # The user identity comes from authentication,
            # never from model-generated arguments.

            tools = ResearchTools(
                db,
                user_id,
            )

            result = tools.run(
                name,
                arguments,
            )

            return sanitize_tool_evidence(
                result
            )

    agent = ResearchAgent(
        run_tool
    )

    return agent.ask(
        question,
        response_mode=response_mode,
        history=history,
    )


def acquire_assistant():

    acquired = assistant_lock.acquire(
        blocking=False
    )

    if not acquired:

        raise HTTPException(
            status_code=503,
            detail=(
                "The local assistant is processing "
                "another request. Please try again."
            ),
            headers={
                "Retry-After": "3",
                "Cache-Control": "no-store",
            },
        )


def public_result(result):

    # Keep technical provider diagnostics in developer
    # smoke tests, rather than exposing them to users.

    limitations = []

    for item in result.get("limitations", []):

        if item.startswith("Language-model"):

            item = (
                "The local AI model could not complete "
                "part of the response. Available "
                "retrieved evidence has been preserved."
            )

        limitations.append(item)

    return {
        **result,
        "limitations": list(
            dict.fromkeys(limitations)
        ),
    }


@router.post("/chat")
def chat(
    request: AssistantRequest,
    response: Response,
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):

    user_id = user.id

    # Release the authentication transaction before
    # potentially slow language-model inference.

    db.rollback()

    response.headers["Cache-Control"] = "no-store"

    acquire_assistant()

    try:

        remove_expired_conversations()

        conversation_id = request.conversation_id

        if conversation_id is None:

            conversation_id = uuid4()

            history = []

        else:

            key = (
                user_id,
                conversation_id,
            )

            conversation = conversations.get(
                key
            )

            if conversation is None:

                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Conversation not found or expired."
                    ),
                    headers={
                        "Cache-Control": "no-store",
                    },
                )

            history = [
                dict(message)
                for message in conversation.history
            ]

        try:

            result = _run_agent(
                user_id,
                request.question,
                request.response_mode,
                history,
            )

        except Exception as exc:

            logger.warning(
                "Assistant request failed: %s",
                type(exc).__name__,
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "The research assistant is "
                    "temporarily unavailable."
                ),
                headers={
                    "Cache-Control": "no-store",
                },
            ) from None

        if result.get("status") in {
            "completed",
            "evidence_only",
        }:

            history.extend([
                {
                    "role": "user",
                    "content": request.question[
                        :MAX_HISTORY_MESSAGE_CHARS
                    ],
                },
                {
                    "role": "assistant",
                    "content": result["answer"][
                        :MAX_HISTORY_MESSAGE_CHARS
                    ],
                },
            ])

        save_conversation(
            user_id,
            conversation_id,
            history,
        )

        return {
            "conversation_id": str(
                conversation_id
            ),

            **public_result(result),
        }

    finally:

        assistant_lock.release()


@router.delete(
    "/conversations/{conversation_id}",
    status_code=204,
)
def reset_conversation(
    conversation_id: UUID,
    user=Depends(get_current_user),
    db: Session = Depends(get_db),
):

    user_id = user.id

    db.rollback()

    acquire_assistant()

    try:

        remove_expired_conversations()

        key = (
            user_id,
            conversation_id,
        )

        if key not in conversations:

            raise HTTPException(
                status_code=404,
                detail=(
                    "Conversation not found or expired."
                ),
            )

        conversations.pop(key)

        return Response(
            status_code=204,
            headers={
                "Cache-Control": "no-store",
            },
        )

    finally:

        assistant_lock.release()
