from __future__ import annotations

import uuid
from fastapi.testclient import TestClient

from app.main import app


def test_signup_unique_email_login_and_me() -> None:
    unique_email = f"midhun.{uuid.uuid4().hex[:8]}@example.com"

    with TestClient(app) as client:
        # 1. Signup creates account and returns Bearer JWT
        signup_res = client.post(
            "/api/v1/auth/signup",
            json={
                "username": "Midhun Thomas",
                "email": unique_email.upper(),  # Normalized to lowercase
                "password": "securePassword123",
            },
        )
        assert signup_res.status_code == 201
        body = signup_res.json()
        assert body["accessToken"]
        assert body["user"]["username"] == "Midhun Thomas"
        assert body["user"]["email"] == unique_email.lower()

        token = body["accessToken"]

        # 2. Duplicate email (even with different casing) is rejected with 409 Conflict
        dup_res = client.post(
            "/api/v1/auth/signup",
            json={
                "username": "Another Name",
                "email": unique_email.lower(),
                "password": "anotherPassword123",
            },
        )
        assert dup_res.status_code == 409
        assert "already exists" in dup_res.json()["detail"].lower()

        # 3. Wrong password returns 401
        bad_login = client.post(
            "/api/v1/auth/login",
            json={"email": unique_email, "password": "wrongPassword"},
        )
        assert bad_login.status_code == 401

        # 4. Valid login succeeds and returns fresh token
        ok_login = client.post(
            "/api/v1/auth/login",
            json={"email": unique_email, "password": "securePassword123"},
        )
        assert ok_login.status_code == 200
        assert ok_login.json()["user"]["email"] == unique_email.lower()

        # 5. /api/v1/auth/me returns authenticated user profile
        me_res = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_res.status_code == 200
        assert me_res.json()["username"] == "Midhun Thomas"
