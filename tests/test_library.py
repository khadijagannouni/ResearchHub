"""Personal library and activity integration tests."""

from uuid import uuid4, UUID

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import select

from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db

from backend.app.models import (
    LibraryEntry,
    InteractionEvent
)

from backend.app.library import (
    get_personalization_history
)


@pytest.fixture
def api():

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

    try:

        with TestClient(app) as client:

            yield client, connection

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            previous
        )

        transaction.rollback()

        connection.close()


def register_researcher(client):

    response = client.post(

        "/api/auth/register",

        json={

            "email": (
                f"researcher-{uuid4().hex}@example.com"
            ),

            "full_name": "Library Test Researcher",

            "password": "ResearchHub-test-password-2026"
        }
    )

    assert response.status_code == 201, response.text

    account = response.json()

    headers = {

        "Authorization": (
            f"Bearer {account['access_token']}"
        )
    }

    return headers, UUID(
        account["user"]["id"]
    )


def update_paper(
    client,
    headers,
    paper_id=4926,
    **actions
):

    response = client.put(

        f"/api/library/{paper_id}",

        headers=headers,

        json=actions
    )

    assert response.status_code == 200, response.text

    return response.json()


def get_events(connection, user_id):

    return list(

        connection.execute(

            select(
                InteractionEvent.event_type
            )

            .where(
                InteractionEvent.user_id == user_id
            )

            .order_by(
                InteractionEvent.id
            )

        ).scalars().all()
    )


def test_library_requires_authentication(api):

    client, _ = api

    assert client.get(
        "/api/library"
    ).status_code == 401

    assert client.get(
        "/api/library/4926"
    ).status_code == 401

    assert client.put(

        "/api/library/4926",

        json={"saved": True}

    ).status_code == 401

    assert client.post(
        "/api/library/4926/view"
    ).status_code == 401


def test_empty_library(api):

    client, _ = api

    headers, _ = register_researcher(client)

    response = client.get(

        "/api/library",

        headers=headers
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] == 0

    assert result["publications"] == []

    assert result["has_more"] is False

    state = client.get(

        "/api/library/4926",

        headers=headers

    ).json()

    assert state["saved"] is False

    assert state["selected"] is False

    assert state["read"] is False


def test_save_publication(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    state = update_paper(

        client,

        headers,

        saved=True
    )

    assert state["saved"] is True

    assert state["saved_at"] is not None

    assert state["selected"] is False

    assert state["read"] is False

    result = client.get(

        "/api/library",

        headers=headers

    ).json()

    assert result["total"] == 1

    assert result["publications"][0]["paper_id"] == 4926

    assert result["publications"][0]["title"]

    assert get_events(
        connection, user_id
    ) == ["save"]


def test_select_and_read_publication(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    state = update_paper(

        client,

        headers,

        selected=True,

        read=True
    )

    assert state["selected"] is True

    assert state["read"] is True

    assert state["selected_at"] is not None

    assert state["read_at"] is not None

    assert state["saved"] is False

    assert set(

        get_events(
            connection,
            user_id
        )

    ) == {"select", "read"}


def test_idempotent_library_updates(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    first = update_paper(
        client, headers, saved=True
    )

    second = update_paper(
        client, headers, saved=True
    )

    assert first == second

    assert get_events(
        connection, user_id
    ) == ["save"]


def test_remove_one_library_status(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    update_paper(

        client,

        headers,

        saved=True,

        read=True
    )

    state = update_paper(

        client,

        headers,

        saved=False
    )

    assert state["saved"] is False

    assert state["saved_at"] is None

    assert state["read"] is True

    assert "unsave" in get_events(
        connection, user_id
    )

    result = client.get(

        "/api/library",

        headers=headers

    ).json()

    assert result["total"] == 1


def test_remove_all_library_statuses(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    update_paper(

        client,

        headers,

        saved=True,

        selected=True,

        read=True
    )

    state = update_paper(

        client,

        headers,

        saved=False,

        selected=False,

        read=False
    )

    assert state["saved"] is False

    assert state["selected"] is False

    assert state["read"] is False

    result = client.get(

        "/api/library",

        headers=headers

    ).json()

    assert result["total"] == 0

    stored = connection.execute(

        select(LibraryEntry.publication_id)

        .where(
            LibraryEntry.user_id == user_id
        )

    ).all()

    assert stored == []

    events = get_events(
        connection, user_id
    )

    assert len(events) == 6

    assert set(events) == {

        "save", "select", "read",

        "unsave", "unselect", "unread"
    }


def test_library_filters_and_pagination(api):

    client, _ = api

    headers, _ = register_researcher(client)

    update_paper(

        client, headers,

        paper_id=0,

        saved=True
    )

    update_paper(

        client, headers,

        paper_id=4926,

        selected=True
    )

    update_paper(

        client, headers,

        paper_id=9422,

        read=True
    )

    expected = {

        "saved": 0,

        "selected": 4926,

        "read": 9422
    }

    for status, paper_id in expected.items():

        response = client.get(

            "/api/library",

            headers=headers,

            params={"status": status}
        )

        assert response.status_code == 200

        result = response.json()

        assert result["total"] == 1

        assert (

            result["publications"][0]["paper_id"]

            == paper_id
        )

    first = client.get(

        "/api/library",

        headers=headers,

        params={"limit": 2, "offset": 0}

    ).json()

    second = client.get(

        "/api/library",

        headers=headers,

        params={"limit": 2, "offset": 2}

    ).json()

    assert first["total"] == 3

    assert first["has_more"] is True

    assert second["has_more"] is False

    ids = [

        item["paper_id"]

        for item in (
            first["publications"]
            + second["publications"]
        )
    ]

    assert len(ids) == 3

    assert set(ids) == {0, 4926, 9422}


def test_library_account_isolation(api):

    client, _ = api

    first, _ = register_researcher(client)

    second, _ = register_researcher(client)

    update_paper(

        client,

        first,

        paper_id=4926,

        saved=True
    )

    second_library = client.get(

        "/api/library",

        headers=second

    ).json()

    assert second_library["total"] == 0

    second_state = client.get(

        "/api/library/4926",

        headers=second

    ).json()

    assert second_state["saved"] is False

    update_paper(

        client,

        second,

        paper_id=4926,

        saved=False
    )

    first_state = client.get(

        "/api/library/4926",

        headers=first

    ).json()

    assert first_state["saved"] is True


def test_invalid_library_requests(api):

    client, _ = api

    headers, _ = register_researcher(client)

    for payload in [

        {},

        {"saved": "yes"},

        {"saved": 1},

        {"selected": None},

        {"unknown_field": True}
    ]:

        response = client.put(

            "/api/library/4926",

            headers=headers,

            json=payload
        )

        assert response.status_code == 422

    response = client.put(

        "/api/library/999999",

        headers=headers,

        json={"saved": True}
    )

    assert response.status_code == 404

    response = client.put(

        "/api/library/-1",

        headers=headers,

        json={"saved": True}
    )

    assert response.status_code == 422

    response = client.get(

        "/api/library",

        headers=headers,

        params={"status": "unknown"}
    )

    assert response.status_code == 422


def test_publication_view_event(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    response = client.post(

        "/api/library/4926/view",

        headers=headers
    )

    assert response.status_code == 204

    assert get_events(
        connection, user_id
    ) == ["view"]

    result = client.get(

        "/api/library",

        headers=headers

    ).json()

    assert result["total"] == 0


def test_personalization_history(api):

    client, connection = api

    headers, user_id = register_researcher(client)

    update_paper(

        client, headers,

        paper_id=0,

        saved=True
    )

    update_paper(

        client, headers,

        paper_id=4926,

        selected=True,

        read=True
    )

    update_paper(

        client, headers,

        paper_id=9422,

        read=True
    )

    client.post(

        "/api/library/100/view",

        headers=headers
    )

    with Session(

        bind=connection,

        join_transaction_mode="create_savepoint"

    ) as db:

        assert get_personalization_history(

            db, user_id

        ) == [0, 4926, 9422]

    update_paper(

        client, headers,

        paper_id=0,

        saved=False
    )

    with Session(

        bind=connection,

        join_transaction_mode="create_savepoint"

    ) as db:

        assert get_personalization_history(

            db, user_id

        ) == [4926, 9422]
