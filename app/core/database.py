from __future__ import annotations

import logging
from typing import Any, Optional

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages local MongoDB connection via Motor with index setup and health status."""

    def __init__(self) -> None:
        self.client: Optional[Any] = None
        self.db: Optional[AsyncIOMotorDatabase] = None
        self.backend_type: str = "disconnected"
        self.connected_url: str = ""

    async def connect(self) -> AsyncIOMotorDatabase:
        settings = get_settings()
        try:
            client = AsyncIOMotorClient(
                settings.mongodb_url,
                serverSelectionTimeoutMS=3000,
                uuidRepresentation="standard",
            )
            await client.admin.command("ping")
            self.client = client
            self.db = client[settings.mongodb_db_name]
            self.backend_type = "mongodb"
            self.connected_url = settings.mongodb_url
            logger.info(
                "Connected to local MongoDB at %s (db=%s)",
                settings.mongodb_url,
                settings.mongodb_db_name,
            )
        except Exception as exc:
            if not settings.mongodb_fallback_in_memory:
                raise
            logger.warning(
                "Local MongoDB unreachable at %s (%s); falling back to AsyncMongoMockClient.",
                settings.mongodb_url,
                exc,
            )
            from mongomock_motor import AsyncMongoMockClient

            mock_client = AsyncMongoMockClient()
            self.client = mock_client
            self.db = mock_client[settings.mongodb_db_name]
            self.backend_type = "mongomock_fallback"
            self.connected_url = "memory://mongomock"

        await self._ensure_indexes()
        return self.db

    async def _ensure_indexes(self) -> None:
        if self.db is None:
            return
        await self.db["users"].create_index("id", unique=True)
        await self.db["users"].create_index("email", unique=True)
        await self.db["users"].create_index("role")
        # Ensure any existing user records in MongoDB have an explicit `role: "user"` field
        await self.db["users"].update_many(
            {"role": {"$exists": False}},
            {"$set": {"role": "user", "isActive": True, "preferredLanguage": "en"}},
        )

        await self.db["meetings"].create_index("id", unique=True)
        await self.db["meetings"].create_index("roomCode", unique=True)
        await self.db["meetings"].create_index([("createdAt", -1)])

        await self.db["sessions"].create_index("id", unique=True)
        await self.db["sessions"].create_index("userId")
        await self.db["sessions"].create_index([("startedAt", -1)])
        await self.db["sessions"].create_index("endedAt")

        await self.db["glossaries"].create_index("id", unique=True)
        await self.db["glossaries"].create_index("sessionId")
        await self.db["glossaries"].create_index("term")

        await self.db["shares"].create_index("id", unique=True)
        await self.db["shares"].create_index("sessionId")
        await self.db["shares"].create_index("expiresAt")

        await self.db["translation_logs"].create_index([("createdAt", -1)])

    async def ping(self) -> dict[str, Any]:
        if self.client is None or self.db is None:
            return {"ok": False, "backend": "disconnected"}
        try:
            if self.backend_type == "mongodb":
                await self.client.admin.command("ping")
            return {
                "ok": True,
                "backend": self.backend_type,
                "database": self.db.name,
                "url": self.connected_url,
            }
        except Exception as exc:
            return {
                "ok": False,
                "backend": self.backend_type,
                "error": str(exc),
            }

    async def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
            self.backend_type = "disconnected"


db_manager = DatabaseManager()


def get_db() -> AsyncIOMotorDatabase:
    if db_manager.db is None:
        raise RuntimeError("Database is not initialized.")
    return db_manager.db
