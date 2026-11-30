from __future__ import annotations

import uuid
from typing import Any, Dict, List, Literal, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.core.japanese import normalize_lang_code
from app.core.security import hash_password, verify_password
from app.models.schemas import AdminUserUpdateRequest, UserPublic, utc_now


class EmailAlreadyExistsError(Exception):
    pass


class AccountSuspendedError(Exception):
    pass


class UserRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.col = db["users"]

    @staticmethod
    def normalize_email(email: str) -> str:
        return email.strip().lower()

    async def _normalize_doc_defaults(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        """Ensures legacy user documents have explicit `role: 'user'` persisted in MongoDB."""
        updates: Dict[str, Any] = {}
        if doc.get("role") not in ("admin", "user"):
            doc["role"] = "user"
            updates["role"] = "user"
        if "isActive" not in doc:
            doc["isActive"] = True
            updates["isActive"] = True
        if "preferredLanguage" not in doc:
            doc["preferredLanguage"] = "en"
            updates["preferredLanguage"] = "en"
        if updates and doc.get("id"):
            await self.col.update_one({"id": doc["id"]}, {"$set": updates})
        return doc

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        norm = self.normalize_email(email)
        return await self.col.find_one({"email": norm}, {"_id": 0})

    async def get_by_id(self, user_id: str) -> Optional[UserPublic]:
        doc = await self.col.find_one({"id": user_id}, {"_id": 0, "password": 0})
        if not doc:
            return None
        doc = await self._normalize_doc_defaults(doc)
        return UserPublic.model_validate(doc)

    async def create_user(
        self,
        *,
        username: str,
        email: str,
        password: str,
        preferred_language: str = "en",
        role: Literal["admin", "user"] = "user",
    ) -> UserPublic:
        norm_email = self.normalize_email(email)
        clean_username = username.strip()

        existing = await self.col.find_one({"email": norm_email}, {"id": 1})
        if existing:
            raise EmailAlreadyExistsError(f"Email '{norm_email}' is already registered.")

        assigned_role: Literal["admin", "user"] = "admin" if role == "admin" else "user"
        lang = normalize_lang_code(preferred_language, default="en")
        now = utc_now()
        user_id = f"usr_{uuid.uuid4().hex[:14]}"
        doc: Dict[str, Any] = {
            "id": user_id,
            "username": clean_username,
            "email": norm_email,
            "role": assigned_role,
            "isActive": True,
            "preferredLanguage": lang,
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
            role=assigned_role,
            isActive=True,
            preferredLanguage=lang,
            createdAt=now,
        )

    async def authenticate(self, *, email: str, password: str) -> Optional[UserPublic]:
        doc = await self.get_by_email(email)
        if not doc or not doc.get("password"):
            return None
        if doc.get("isActive") is False:
            raise AccountSuspendedError("This account has been suspended by an administrator.")
        if not verify_password(password, doc["password"]):
            return None
        doc = await self._normalize_doc_defaults(doc)
        return UserPublic(
            id=doc["id"],
            username=doc["username"],
            email=doc["email"],
            role=doc["role"],
            isActive=doc["isActive"],
            preferredLanguage=doc["preferredLanguage"],
            createdAt=doc["createdAt"],
        )

    async def list_users(self, search: Optional[str] = None, limit: int = 200) -> List[UserPublic]:
        query: Dict[str, Any] = {}
        if search and search.strip():
            q = search.strip()
            query = {
                "$or": [
                    {"username": {"$regex": q, "$options": "i"}},
                    {"email": {"$regex": q, "$options": "i"}},
                ]
            }
        cursor = self.col.find(query, {"_id": 0, "password": 0}).sort("createdAt", -1).limit(limit)
        docs = await cursor.to_list(length=limit)
        results: List[UserPublic] = []
        for d in docs:
            d = await self._normalize_doc_defaults(d)
            results.append(UserPublic.model_validate(d))
        return results

    async def update_user(
        self,
        user_id: str,
        patch: AdminUserUpdateRequest,
    ) -> Optional[UserPublic]:
        updates: Dict[str, Any] = {}
        if patch.username is not None:
            updates["username"] = patch.username.strip()
        if patch.role is not None:
            updates["role"] = patch.role
        if patch.isActive is not None:
            updates["isActive"] = patch.isActive
        if patch.preferredLanguage is not None:
            updates["preferredLanguage"] = normalize_lang_code(patch.preferredLanguage, default="en")
        if patch.newPassword:
            updates["password"] = hash_password(patch.newPassword)

        if updates:
            await self.col.update_one({"id": user_id}, {"$set": updates})
        return await self.get_by_id(user_id)

    async def delete_user(self, user_id: str) -> bool:
        res = await self.col.delete_one({"id": user_id})
        return res.deleted_count > 0
