"""Research interest onboarding integration tests."""

from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db


TEST_PASSWORD = "ResearchHub-test-password-2026"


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


def register_researcher(client):

    response = client.post(
        "/api/auth/register",
        json={
            "email": (
                f"researcher-{uuid4().hex}@example.com"
            ),
            "full_name": "Test Researcher",
            "password": TEST_PASSWORD
        }
    )

    assert response.status_code == 201, response.text

    account = response.json()

    headers = {
        "Authorization": (
            f"Bearer {account['access_token']}"
        )
    }

    return headers


def test_profile_requires_authentication(client):

    response = client.get(
        "/api/profile/interests"
    )

    assert response.status_code == 401

    response = client.put(
        "/api/profile/interests",
        json={
            "interests": ["Machine Learning"]
        }
    )

    assert response.status_code == 401

    response = client.get(
        "/api/profile/topics"
    )

    assert response.status_code == 401


def test_new_researcher_requires_onboarding(client):

    headers = register_researcher(client)

    response = client.get(
        "/api/profile/interests",
        headers=headers
    )

    assert response.status_code == 200

    result = response.json()

    assert result["interests"] == []
    assert result["onboarding_completed"] is False
    assert result["onboarding_completed_at"] is None


def test_save_and_normalize_interests(client):

    headers = register_researcher(client)

    response = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": [
                "  Machine   Learning  ",
                "machine learning",
                "Computer Vision",
                "Neural Networks",
                "   "
            ]
        }
    )

    assert response.status_code == 200, response.text

    result = response.json()

    assert result["interests"] == [
        "Machine Learning",
        "Computer Vision",
        "Neural Networks"
    ]

    assert result["onboarding_completed"] is True

    assert result["onboarding_completed_at"] is not None

    stored = client.get(
        "/api/profile/interests",
        headers=headers
    )

    assert stored.json() == result

    account = client.get(
        "/api/auth/me",
        headers=headers
    )

    assert account.json()["onboarding_completed"] is True


def test_update_existing_interests(client):

    headers = register_researcher(client)

    first = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": ["Machine Learning"]
        }
    )

    assert first.status_code == 200

    second = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": [
                "Bioinformatics",
                "Structural Biology"
            ]
        }
    )

    assert second.status_code == 200

    assert second.json()["interests"] == [
        "Bioinformatics",
        "Structural Biology"
    ]

    assert (
        first.json()["onboarding_completed_at"]
        == second.json()["onboarding_completed_at"]
    )

    stored = client.get(
        "/api/profile/interests",
        headers=headers
    )

    assert stored.json()["interests"] == [
        "Bioinformatics",
        "Structural Biology"
    ]


def test_explicit_onboarding_skip(client):

    headers = register_researcher(client)

    response = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": [],
            "skip": True
        }
    )

    assert response.status_code == 200

    assert response.json()["interests"] == []
    assert response.json()["onboarding_completed"] is True


def test_empty_interests_without_skip(client):

    headers = register_researcher(client)

    response = client.put(
        "/api/profile/interests",
        headers=headers,
        json={
            "interests": []
        }
    )

    assert response.status_code == 422

    stored = client.get(
        "/api/profile/interests",
        headers=headers
    )

    assert stored.json()["onboarding_completed"] is False


def test_invalid_interests(client):

    headers = register_researcher(client)

    invalid_payloads = [
        {"interests": ["x" * 301]},
        {"interests": [123]},
        {"interests": "machine learning"},
        {"interests": ["   "]},
        {"interests": ["bad\x00interest"]},
        {
            "interests": [
                f"Topic {i}"
                for i in range(51)
            ]
        },
        {
            "interests": ["Machine Learning"],
            "skip": True
        }
    ]

    for payload in invalid_payloads:

        response = client.put(
            "/api/profile/interests",
            headers=headers,
            json=payload
        )

        assert response.status_code == 422, response.text


def test_researcher_interest_isolation(client):

    first_headers = register_researcher(client)
    second_headers = register_researcher(client)

    first = client.put(
        "/api/profile/interests",
        headers=first_headers,
        json={
            "interests": ["Artificial Intelligence"]
        }
    )

    second = client.put(
        "/api/profile/interests",
        headers=second_headers,
        json={
            "interests": ["Molecular Biology"]
        }
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_profile = client.get(
        "/api/profile/interests",
        headers=first_headers
    )

    second_profile = client.get(
        "/api/profile/interests",
        headers=second_headers
    )

    assert first_profile.json()["interests"] == [
        "Artificial Intelligence"
    ]

    assert second_profile.json()["interests"] == [
        "Molecular Biology"
    ]


def test_research_topic_catalog(client):

    headers = register_researcher(client)

    response = client.get(
        "/api/profile/topics",
        headers=headers
    )

    assert response.status_code == 200

    domains = response.json()

    assert domains

    assert all(
        domain["domain"] and domain["topics"]
        for domain in domains
    )

    names = [
        domain["domain"]
        for domain in domains
    ]

    assert names == sorted(set(names))

    for domain in domains:

        assert domain["topics"] == sorted(
            set(domain["topics"])
        )
