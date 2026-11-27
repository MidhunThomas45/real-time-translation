from __future__ import annotations

import uuid
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.core.security import hash_password, verify_password
from app.models.schemas import UserPublic, utc_now


class EmailAlreadyExistsError(Exception):
    pass


class UserRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.col = db["users"]

    @staticmethod
    def normalize_email(email: str) -> str:
        return email.strip().lower()

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        norm = self.normalize_email(email)
        return await self.col.find_one({"email": norm}, {"_id": 0})

    async def get_by_id(self, user_id: str) -> Optional[UserPublic]:
        doc = await self.col.find_one({"id": user_id}, {"_id": 0, "password": 0})
        return UserPublic.model_validate(doc) if doc else None

    async def create_user(
        self,
        *,
        username: str,
        email: str,
        password: str,
    ) -> UserPublic:
        norm_email = self.normalize_email(email)
        clean_username = username.strip()

        existing = await self.col.find_one({"email": norm_email}, {"id": 1})
        if existing:
            raise EmailAlreadyExistsError(f"Email '{norm_email}' is already registered.")

        now = utc_now()
        user_id = f"usr_{uuid.uuid4().hex[:14]}"
        doc: Dict[str, Any] = {
            "id": user_id,
            "username": clean_username,
            "email": norm_email,
            "password": hash_password(password),
            "createdAt": now.isoformat(),
        }
        try:
            await self.col.insert_one(doc)
        except DuplicateKeyError as exc:
            raise EmailAlreadyExistsError(f"Email '{norm_email}' is already registered.") from exc

        return UserPublic(
            id=user_id,
            username=clean_username,
            email=norm_email,
            createdAt=now,
        )

    async def authenticate(self, *, email: str, password: str) -> Optional[UserPublic]:
        doc = await self.get_by_email(email)
        if not doc or not doc.get("password"):
            return None
        if not verify_password(password, doc["password"]):
            return None
        return UserPublic(
            id=doc["id"],
            username=doc["username"],
            email=doc["email"],
            createdAt=doc["createdAt"],
        )
