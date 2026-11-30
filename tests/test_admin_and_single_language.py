from __future__ import annotations

import asyncio
import uuid
from fastapi.testclient import TestClient

from app.core.database import get_db
from app.main import app


def test_default_user_role_db_admin_bootstrap_and_user_management() -> None:
    first_email = f"owner.{uuid.uuid4().hex[:8]}@example.com"
    member_email = f"member.{uuid.uuid4().hex[:8]}@example.com"

    with TestClient(app) as client:
        # 1. Every new signup strictly defaults to `role: "user"`
        s1 = client.post(
            "/api/v1/auth/signup",
            json={
                "username": "Midhun Owner",
                "email": first_email,
                "password": "ownerPassword123",
                "preferredLanguage": "en",
            },
        )
        assert s1.status_code == 201
        user_id = s1.json()["user"]["id"]
        token = s1.json()["accessToken"]
        assert s1.json()["user"]["role"] == "user"

        # Non-admin user cannot access /api/v1/admin/overview (403 Forbidden)
        forbidden = client.get(
            "/api/v1/admin/overview",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert forbidden.status_code == 403

        # 2. Simulate manual one-time DB update (`role: "admin"`) in MongoDB `users` collection
        async def _promote() -> None:
            await get_db()["users"].update_one({"id": user_id}, {"$set": {"role": "admin"}})

        assert client.portal is not None
        client.portal.call(_promote)

        # 3. /api/v1/auth/me immediately reflects `role: "admin"` and unlocks Admin APIs
        me = client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me.status_code == 200
        assert me.json()["role"] == "admin"

        ov = client.get(
            "/api/v1/admin/overview",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert ov.status_code == 200

        # 4. Admin can now create, promote/demote, suspend, and delete other users
        created_u = client.post(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "username": "Tanaka Member",
                "email": member_email,
                "password": "memberPassword123",
                "preferredLanguage": "ja",
                "role": "user",
            },
        )
        assert created_u.status_code == 201
        member_id = created_u.json()["id"]
        assert created_u.json()["role"] == "user"

        promoted = client.patch(
            f"/api/v1/admin/users/{member_id}",
            headers={"Authorization": f"Bearer {token}"},
            json={"role": "admin"},
        )
        assert promoted.status_code == 200
        assert promoted.json()["role"] == "admin"

        del_u = client.delete(
            f"/api/v1/admin/users/{member_id}",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert del_u.status_code == 200
