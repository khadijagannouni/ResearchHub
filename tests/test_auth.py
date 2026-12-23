"""Authentication API integration tests."""

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from fastapi.testclient import TestClient

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from backend.app.main import app
from backend.app.database import engine
from backend.app.db_session import get_db
from backend.app.models import User, AuthSession

from backend.app.security import (
    hash_password,
    verify_password,
    hash_session_token
)


TEST_PASSWORD = "ResearchHub-test-password-2026"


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


def register_user(client, email=None):

    if email is None:

        email = (
            f"researcher-{uuid4().hex}@example.com"
        )

    response = client.post(
        "/api/auth/register",
        json={
            "email": email,
            "full_name": "Test Researcher",
            "password": TEST_PASSWORD
        }
    )

    assert response.status_code == 201, response.text

    return response.json()


def auth_headers(token):

    return {
        "Authorization": f"Bearer {token}"
    }


def test_password_hashing():

    first = hash_password(TEST_PASSWORD)
    second = hash_password(TEST_PASSWORD)

    assert first != second

    assert TEST_PASSWORD not in first

    assert verify_password(
        TEST_PASSWORD,
        first
    )

    assert not verify_password(
        "incorrect-password",
        first
    )

    assert not verify_password(
        TEST_PASSWORD,
        "invalid-hash"
    )


def test_registration(api):

    client, connection = api

    result = register_user(client)

    assert result["token_type"] == "bearer"

    assert result["user"]["id"]

    assert result["user"]["onboarding_completed"] is False

    assert "password_hash" not in result["user"]

    assert "password" not in result["user"]

    stored_hash = connection.execute(
        select(User.password_hash).where(
            User.email == result["user"]["email"]
        )
    ).scalar_one()

    assert stored_hash != TEST_PASSWORD

    assert verify_password(
        TEST_PASSWORD,
        stored_hash
    )

    token = result["access_token"]

    stored_token_hash = connection.execute(
        select(AuthSession.token_hash).where(
            AuthSession.token_hash == hash_session_token(token)
        )
    ).scalar_one()

    assert stored_token_hash != token


def test_duplicate_email(api):

    client, _ = api

    user = register_user(client)

    response = client.post(
        "/api/auth/register",
        json={
            "email": user["user"]["email"].upper(),
            "full_name": "Duplicate Researcher",
            "password": TEST_PASSWORD
        }
    )

    assert response.status_code == 409


def test_invalid_registration(api):

    client, _ = api

    cases = [
        {
            "email": "invalid-email",
            "full_name": "Test Researcher",
            "password": TEST_PASSWORD
        },
        {
            "email": "researcher@example.com",
            "full_name": "Test Researcher",
            "password": "short"
        },
        {
            "email": "researcher@example.com",
            "full_name": "   ",
            "password": TEST_PASSWORD
        }
    ]

    for payload in cases:

        response = client.post(
            "/api/auth/register",
            json=payload
        )

        assert response.status_code == 422


def test_login(api):

    client, _ = api

    registered = register_user(client)

    response = client.post(
        "/api/auth/login",
        json={
            "email": registered["user"]["email"],
            "password": TEST_PASSWORD
        }
    )

    assert response.status_code == 200

    logged_in = response.json()

    assert logged_in["user"]["id"] == (
        registered["user"]["id"]
    )

    assert logged_in["access_token"] != (
        registered["access_token"]
    )

    assert response.headers[
        "cache-control"
    ] == "no-store"


def test_invalid_login(api):

    client, _ = api

    registered = register_user(client)

    for email in [
        registered["user"]["email"],
        f"unknown-{uuid4().hex}@example.com"
    ]:

        response = client.post(
            "/api/auth/login",
            json={
                "email": email,
                "password": "incorrect-password"
            }
        )

        assert response.status_code == 401

        assert response.json()["detail"] == (
            "Invalid email or password"
        )


def test_protected_account_endpoint(api):

    client, _ = api

    response = client.get("/api/auth/me")

    assert response.status_code == 401

    response = client.get(
        "/api/auth/me",
        headers=auth_headers("invalid-token")
    )

    assert response.status_code == 401

    registered = register_user(client)

    response = client.get(
        "/api/auth/me",
        headers=auth_headers(
            registered["access_token"]
        )
    )

    assert response.status_code == 200

    assert response.json()["id"] == (
        registered["user"]["id"]
    )

    assert "password_hash" not in response.json()


def test_logout(api):

    client, _ = api

    registered = register_user(client)

    headers = auth_headers(
        registered["access_token"]
    )

    response = client.post(
        "/api/auth/logout",
        headers=headers
    )

    assert response.status_code == 204

    response = client.get(
        "/api/auth/me",
        headers=headers
    )

    assert response.status_code == 401


def test_expired_session(api):

    client, connection = api

    registered = register_user(client)

    token = registered["access_token"]

    connection.execute(
        update(AuthSession).where(
            AuthSession.token_hash == hash_session_token(token)
        ).values(
            expires_at=(
                datetime.now(timezone.utc)
                - timedelta(hours=1)
            )
        )
    )

    response = client.get(
        "/api/auth/me",
        headers=auth_headers(token)
    )

    assert response.status_code == 401


def test_account_isolation(api):

    client, _ = api

    first = register_user(client)
    second = register_user(client)

    assert first["user"]["id"] != second["user"]["id"]

    for account in [first, second]:

        response = client.get(
            "/api/auth/me",
            headers=auth_headers(
                account["access_token"]
            )
        )

        assert response.status_code == 200

        assert response.json()["id"] == (
            account["user"]["id"]
        )
