"""Complete researcher journey and backend integration tests."""

from uuid import uuid4

import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db

from backend.app import recommendations


PASSWORD = "ResearchHub-integration-test-2026"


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
    app.dependency_overrides[get_db] = override_get_db

    try:

        with TestClient(app) as test_client:
            yield test_client

    finally:

        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)

        transaction.rollback()
        connection.close()


def register(client):

    email = f"integration-{uuid4().hex}@example.com"

    response = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "full_name": "Integration Test Researcher",
            "password": PASSWORD
        }
    )

    assert response.status_code == 201, response.text

    result = response.json()

    headers = {
        "Authorization": f"Bearer {result['access_token']}"
    }

    return email, headers


def onboard(client, headers, interests):

    response = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": interests,
            "skip": not interests
        }
    )

    assert response.status_code == 200, response.text
    assert response.json()["onboarding_completed"] is True


def recommend(client, headers, strategy="optimized_hybrid"):

    response = client.get(
        "/api/recommendations",
        headers=headers,
        params={"strategy": strategy}
    )

    assert response.status_code == 200, response.text

    return response.json()


def test_health_and_api_contract(client):

    assert client.get("/api/health").status_code == 200

    assert client.get(
        "/api/health/database"
    ).status_code == 200

    response = client.get("/openapi.json")

    assert response.status_code == 200

    paths = response.json()["paths"]

    expected = {
        "/api/auth/register": {"post"},
        "/api/auth/login": {"post"},
        "/api/auth/me": {"get"},
        "/api/auth/logout": {"post"},
        "/api/profile/interests": {"get", "put"},
        "/api/profile/topics": {"get"},
        "/api/publications": {"get"},
        "/api/publications/{paper_id}": {"get"},
        "/api/library": {"get"},
        "/api/library/{paper_id}": {"get", "put"},
        "/api/library/{paper_id}/view": {"post"},
        "/api/recommendations": {"get"},
        "/api/recommendations/strategies": {"get"}
    }

    for path, methods in expected.items():

        assert path in paths
        assert methods.issubset(paths[path])


def test_complete_researcher_journey(client):

    # 1. Registration.
    email, headers = register(client)

    response = client.get(
        "/api/auth/me",
        headers=headers
    )

    assert response.status_code == 200
    assert response.json()["onboarding_completed"] is False

    # 2. Research interest onboarding.
    interests = [
        "machine learning",
        "neural networks",
        "artificial intelligence"
    ]

    onboard(client, headers, interests)

    # 3. Initial personalized recommendations.
    initial = recommend(client, headers)

    assert initial["recommendation_count"] == 10
    assert initial["history_size"] == 0
    assert initial["ranking_source"] == "declared_interests"

    original_ids = [
        item["paper_id"]
        for item in initial["recommendations"]
    ]

    paper_id = original_ids[0]

    # 4. Search the publication catalog.
    search = client.get(
        "/api/publications",
        headers=headers,
        params={"q": "machine learning"}
    )

    assert search.status_code == 200
    assert search.json()["total"] > 0

    # 5. Open a recommended publication.
    detail = client.get(
        f"/api/publications/{paper_id}",
        headers=headers
    )

    assert detail.status_code == 200
    assert detail.json()["paper_id"] == paper_id
    assert "abstract" in detail.json()

    # 6. Record a view.
    viewed = client.post(
        f"/api/library/{paper_id}/view",
        headers=headers
    )

    assert viewed.status_code == 204

    # 7. Save, select and read a publication.
    saved = client.put(
        f"/api/library/{paper_id}",
        headers=headers,
        json={
            "saved": True,
            "selected": True,
            "read": True
        }
    )

    assert saved.status_code == 200
    assert saved.json()["saved"] is True
    assert saved.json()["read"] is True

    # 8. Verify the personal library.
    library = client.get(
        "/api/library",
        headers=headers
    )

    assert library.status_code == 200
    assert library.json()["total"] == 1

    assert library.json()["publications"][0][
        "paper_id"
    ] == paper_id

    # 9. Generate updated hybrid recommendations.
    updated = recommend(client, headers)

    assert updated["history_size"] == 1
    assert updated["ranking_source"] == "dynamic_hybrid"

    assert paper_id not in [
        item["paper_id"]
        for item in updated["recommendations"]
    ]

    # 10. Verify readable recommendation explanations.
    for item in updated["recommendations"]:

        assert item["explanation"]["available"]
        assert item["explanation"]["summary"]
        assert item["explanation"]["reasons"]

    # 11. Verify all advanced recommendation strategies.
    for strategy in [
        "diversity",
        "discovery",
        "topic_popularity"
    ]:

        result = recommend(
            client,
            headers,
            strategy
        )

        assert result["strategy"] == strategy
        assert result["recommendation_count"] == 10

        assert paper_id not in [
            item["paper_id"]
            for item in result["recommendations"]
        ]

    # 12. Logout.
    logout = client.post(
        "/api/auth/logout",
        headers=headers
    )

    assert logout.status_code == 204

    assert client.get(
        "/api/recommendations",
        headers=headers
    ).status_code == 401

    # 13. Login again.
    login = client.post(
        "/api/auth/login",
        json={
            "email": email,
            "password": PASSWORD
        }
    )

    assert login.status_code == 200

    account = login.json()

    assert account["user"]["onboarding_completed"] is True

    new_headers = {
        "Authorization": (
            f"Bearer {account['access_token']}"
        )
    }

    # 14. Verify persistent researcher preferences.
    profile = client.get(
        "/api/profile/interests",
        headers=new_headers
    )

    assert profile.json()["interests"] == interests

    restored = recommend(client, new_headers)

    assert restored["history_size"] == 1

    assert [
        item["paper_id"]
        for item in restored["recommendations"]
    ] == [
        item["paper_id"]
        for item in updated["recommendations"]
    ]

    # 15. Remove all active publication signals.
    removed = client.put(
        f"/api/library/{paper_id}",
        headers=new_headers,
        json={
            "saved": False,
            "selected": False,
            "read": False
        }
    )

    assert removed.status_code == 200

    final = recommend(client, new_headers)

    assert final["history_size"] == 0

    assert [
        item["paper_id"]
        for item in final["recommendations"]
    ] == original_ids


def test_session_revocation_isolation(client):

    email, first_headers = register(client)

    login = client.post(
        "/api/auth/login",
        json={
            "email": email,
            "password": PASSWORD
        }
    )

    assert login.status_code == 200

    second_headers = {
        "Authorization": (
            f"Bearer {login.json()['access_token']}"
        )
    }

    assert client.post(
        "/api/auth/logout",
        headers=first_headers
    ).status_code == 204

    assert client.get(
        "/api/auth/me",
        headers=first_headers
    ).status_code == 401

    assert client.get(
        "/api/auth/me",
        headers=second_headers
    ).status_code == 200


def test_credentials_not_exposed_in_validation(client):

    secret = "Private-test-password-2026"

    response = client.post(
        "/api/auth/register",
        json={
            "email": "x",
            "full_name": "Test Researcher",
            "password": secret
        }
    )

    assert response.status_code == 422
    assert secret not in response.text


@pytest.mark.parametrize("remaining", [0, 1])
def test_catalog_exhaustion(client, monkeypatch, remaining):

    _, headers = register(client)

    onboard(client, headers, [])

    n_papers = 16980

    history = list(range(n_papers - remaining))

    # Simulate an almost exhausted catalog without
    # inserting thousands of artificial library entries.
    monkeypatch.setattr(
        recommendations,
        "load_researcher_profile",
        lambda db, user_id: ([], history)
    )

    response = client.get(
        "/api/recommendations",
        headers=headers,
        params={"k": 10}
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["requested_k"] == 10

    assert result["recommendation_count"] == remaining

    assert len(result["recommendations"]) == remaining

    if remaining == 0:

        assert result["ranking_source"] == "catalog_exhausted"

    else:

        assert result["recommendations"][0][
            "paper_id"
        ] == n_papers - 1
