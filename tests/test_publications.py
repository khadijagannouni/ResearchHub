"""Publication search and filtering integration tests."""

from uuid import uuid4

import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db


@pytest.fixture
def client():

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

        with TestClient(app) as test_client:

            yield test_client

    finally:

        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            previous
        )

        transaction.rollback()
        connection.close()


@pytest.fixture
def headers(client):

    response = client.post(

        "/api/auth/register",

        json={

            "email": (
                f"researcher-{uuid4().hex}@example.com"
            ),

            "full_name": "Publication Test Researcher",

            "password": "ResearchHub-test-password-2026"
        }
    )

    assert response.status_code == 201, response.text

    return {

        "Authorization": (
            f"Bearer {response.json()['access_token']}"
        )
    }


def test_publications_require_authentication(client):

    response = client.get(
        "/api/publications"
    )

    assert response.status_code == 401

    response = client.get(
        "/api/publications/4926"
    )

    assert response.status_code == 401


def test_browse_publications(client, headers):

    response = client.get(

        "/api/publications",

        headers=headers
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] == 16980

    assert result["limit"] == 20

    assert len(result["publications"]) == 20

    assert result["has_more"] is True

    assert result["publications"][0]["paper_id"] == 0


def test_keyword_search(client, headers):

    response = client.get(

        "/api/publications",

        headers=headers,

        params={
            "q": "protein",
            "limit": 10
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] > 0

    assert len(result["publications"]) == 10

    # Confirm that each result actually matches.
    for paper in result["publications"]:

        detail = client.get(

            f"/api/publications/{paper['paper_id']}",

            headers=headers
        )

        assert detail.status_code == 200

        data = detail.json()

        text = (
            data["title"] + " " + data["abstract"]
        ).lower()

        assert "protein" in text


def test_case_insensitive_search(client, headers):

    first = client.get(

        "/api/publications",

        headers=headers,

        params={"q": "machine learning"}
    )

    second = client.get(

        "/api/publications",

        headers=headers,

        params={"q": "MACHINE LEARNING"}
    )

    assert first.status_code == 200
    assert second.status_code == 200

    assert first.json()["total"] > 0

    assert first.json()["total"] == (
        second.json()["total"]
    )

    assert first.json()["publications"] == (
        second.json()["publications"]
    )


def test_domain_filter(client, headers):

    catalog = client.get(

        "/api/profile/topics",

        headers=headers

    ).json()

    domain = catalog[0]["domain"]

    response = client.get(

        "/api/publications",

        headers=headers,

        params={
            "domain": domain
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] > 0

    for paper in result["publications"]:

        assert any(

            item["domain"] == domain

            for item in paper["research_topics"]
        )


def test_combined_topic_filter(client, headers):

    catalog = client.get(

        "/api/profile/topics",

        headers=headers

    ).json()

    domain = catalog[0]["domain"]
    topic = catalog[0]["topics"][0]

    response = client.get(

        "/api/publications",

        headers=headers,

        params={
            "domain": domain,
            "topic": topic
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] > 0

    for paper in result["publications"]:

        assert {

            "domain": domain,

            "topic": topic

        } in paper["research_topics"]


def test_no_search_results(client, headers):

    response = client.get(

        "/api/publications",

        headers=headers,

        params={
            "q": "zzzxxyyunrecognizedresearchterm"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total"] == 0

    assert result["publications"] == []

    assert result["has_more"] is False


def test_publication_detail(client, headers):

    response = client.get(

        "/api/publications/4926",

        headers=headers
    )

    assert response.status_code == 200

    paper = response.json()

    assert paper["paper_id"] == 4926

    assert paper["title"]

    assert "abstract" in paper

    assert isinstance(
        paper["research_topics"],
        list
    )

    assert paper["source"] == "CiteULike-a"


def test_missing_publication(client, headers):

    response = client.get(

        "/api/publications/999999",

        headers=headers
    )

    assert response.status_code == 404


def test_invalid_search_parameters(client, headers):

    cases = [

        {"limit": 0},

        {"limit": 101},

        {"offset": -1},

        {"q": "x" * 201},

        {"q": "bad\x00query"}
    ]

    for parameters in cases:

        response = client.get(

            "/api/publications",

            headers=headers,

            params=parameters
        )

        assert response.status_code == 422


def test_publication_pagination(client, headers):

    first = client.get(

        "/api/publications",

        headers=headers,

        params={
            "limit": 10,
            "offset": 0
        }

    ).json()

    second = client.get(

        "/api/publications",

        headers=headers,

        params={
            "limit": 10,
            "offset": 10
        }

    ).json()

    first_ids = [

        paper["paper_id"]

        for paper in first["publications"]
    ]

    second_ids = [

        paper["paper_id"]

        for paper in second["publications"]
    ]

    assert first_ids == list(range(10))

    assert second_ids == list(range(10, 20))

    assert not set(first_ids).intersection(
        second_ids
    )

    assert first["total"] == second["total"]

    last = client.get(

        "/api/publications",

        headers=headers,

        params={
            "limit": 20,
            "offset": 16970
        }

    ).json()

    assert len(last["publications"]) == 10

    assert last["has_more"] is False
