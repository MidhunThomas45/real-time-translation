from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.schemas import SessionRecord, ShareCreateRequest, utc_now

_PBKDF2_ITERATIONS = 200_000


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _hash_password(password: str, salt: bytes) -> str:
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    return dk.hex()


class ShareRepository:
    """
    Cicada `server/src/shares.js` equivalent stored in MongoDB:
    - Raw management token is returned ONLY once on creation; only SHA-256 hash is persisted.
    - Optional PBKDF2-SHA256 password gate with failed-attempt counter.
    """

    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.col = db["shares"]

    async def create_share(
        self, session: SessionRecord, req: ShareCreateRequest
    ) -> Dict[str, Any]:
        share_id = secrets.token_urlsafe(9)
        manage_token = secrets.token_urlsafe(24)
        now = utc_now()
        expires_at = now + timedelta(days=req.days)

        snapshot = session.model_dump(mode="json", by_alias=True)
        if req.scope == "notes":
            snapshot["lines"] = []

        pw_record: Optional[Dict[str, Any]] = None
        if req.password:
            salt = secrets.token_bytes(16)
            pw_record = {
                "salt": salt.hex(),
                "hash": _hash_password(req.password, salt),
                "iter": _PBKDF2_ITERATIONS,
            }

        doc = {
            "id": share_id,
            "sessionId": session.id,
            "scope": req.scope,
            "createdAt": now.isoformat(),
            "expiresAt": expires_at.isoformat(),
            "revokedAt": None,
            "tokenHash": _hash_token(manage_token),
            "password": pw_record,
            "views": 0,
            "failedAttempts": 0,
            "snapshot": snapshot,
        }
        await self.col.insert_one(doc)
        return {
            "id": share_id,
            "sessionId": session.id,
            "scope": req.scope,
            "url": f"/api/v1/shares/{share_id}",
            "manageToken": manage_token,
            "passwordProtected": pw_record is not None,
            "expiresAt": expires_at.isoformat(),
        }

    async def read_share(
        self, share_id: str, password: Optional[str] = None
    ) -> Dict[str, Any]:
        doc = await self.col.find_one({"id": share_id}, {"_id": 0})
        if not doc or doc.get("revokedAt"):
            return {"status": "not_found"}

        expires_at = datetime.fromisoformat(doc["expiresAt"].replace("Z", "+00:00"))
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if utc_now() >= expires_at:
            return {"status": "expired"}

        if doc.get("failedAttempts", 0) >= 10:
            return {"status": "locked"}

        pw = doc.get("password")
        if pw:
            if not password:
                return {"status": "password_required", "id": share_id, "scope": doc["scope"]}
            salt = bytes.fromhex(pw["salt"])
            candidate = _hash_password(password, salt)
            if not hmac.compare_digest(candidate, pw["hash"]):
                await self.col.update_one(
                    {"id": share_id}, {"$inc": {"failedAttempts": 1}}
                )
                return {"status": "wrong_password"}

        await self.col.update_one({"id": share_id}, {"$inc": {"views": 1}})
        return {
            "status": "ok",
            "id": share_id,
            "scope": doc["scope"],
            "expiresAt": doc["expiresAt"],
            "views": doc.get("views", 0) + 1,
            "record": doc["snapshot"],
        }

    async def revoke_share(self, share_id: str, manage_token: str) -> str:
        doc = await self.col.find_one({"id": share_id}, {"tokenHash": 1, "revokedAt": 1})
        if not doc:
            return "not_found"
        candidate_hash = _hash_token(manage_token)
        if not hmac.compare_digest(candidate_hash, doc["tokenHash"]):
            return "forbidden"
        if not doc.get("revokedAt"):
            await self.col.update_one(
                {"id": share_id}, {"$set": {"revokedAt": utc_now().isoformat()}}
            )
        return "revoked"
