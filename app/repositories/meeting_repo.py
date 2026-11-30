from __future__ import annotations

import secrets
import string
import uuid
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError

from app.models.meeting_schemas import MeetingCreateRequest, MeetingRoomRecord
from app.models.schemas import JapaneseOptions, SessionCreateRequest, utc_now
from app.repositories.session_repo import SessionRepository

_ROOM_ALPHABET = string.ascii_lowercase


def _generate_room_code() -> str:
    """Generates a human-friendly Zoom/Meet style room code like 'kze-jpna-mth'."""
    p1 = "".join(secrets.choice(_ROOM_ALPHABET) for _ in range(3))
    p2 = "".join(secrets.choice(_ROOM_ALPHABET) for _ in range(4))
    p3 = "".join(secrets.choice(_ROOM_ALPHABET) for _ in range(3))
    return f"{p1}-{p2}-{p3}"


class MeetingRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.db = db
        self.col = db["meetings"]
        self.session_repo = SessionRepository(db)

    async def create_room(
        self,
        req: MeetingCreateRequest,
        *,
        host_user_id: Optional[str] = None,
        host_name: str = "Host",
    ) -> MeetingRoomRecord:
        now = utc_now()
        clean_title = (req.title or "").strip() or f"AI Multilingual Meeting ({now.strftime('%H:%M')})"
        effective_host = (req.hostName or "").strip() or host_name or "Host"

        host_lang = req.defaultSpeakingLang or req.language or "en"
        target_lang = req.defaultListeningLang or ("ja" if host_lang == "en" else "en")

        # Create backing SessionRecord so AI Notes, Fishbone Diagrams & SRT/Markdown exports work seamlessly
        linked_session = await self.session_repo.create_session(
            SessionCreateRequest(
                title=clean_title,
                sourceLang=host_lang,
                targetLang=target_lang,
                room=True,
                japaneseOptions=JapaneseOptions(register_style=req.registerStyle),
            ),
            user_id=host_user_id,
        )

        for _ in range(6):
            room_code = _generate_room_code()
            room_id = f"mtg_{uuid.uuid4().hex[:12]}"
            record = MeetingRoomRecord(
                id=room_id,
                roomCode=room_code,
                sessionId=linked_session.id,
                title=clean_title,
                hostUserId=host_user_id,
                hostName=effective_host,
                registerStyle=req.registerStyle,
                active=True,
                createdAt=now,
            )
            doc = record.model_dump(mode="json")
            doc["utterances"] = []
            try:
                await self.col.insert_one(doc)
                return record
            except DuplicateKeyError:
                continue

        raise RuntimeError("Could not allocate a unique meeting room code.")

    async def get_by_code(self, room_code: str) -> Optional[MeetingRoomRecord]:
        norm = room_code.strip().lower()
        doc = await self.col.find_one({"roomCode": norm}, {"_id": 0, "utterances": 0})
        if not doc:
            return None
        return MeetingRoomRecord.model_validate(doc)

    async def list_rooms(
        self,
        *,
        user_id: Optional[str] = None,
        limit: int = 30,
    ) -> List[MeetingRoomRecord]:
        query: Dict[str, Any] = {}
        if user_id:
            query["hostUserId"] = user_id
        cursor = (
            self.col.find(query, {"_id": 0, "utterances": 0})
            .sort("createdAt", -1)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        return [MeetingRoomRecord.model_validate(d) for d in docs]

    async def append_utterance(
        self,
        room_code: str,
        utterance: Dict[str, Any],
    ) -> None:
        await self.col.update_one(
            {"roomCode": room_code.strip().lower()},
            {
                "$push": {"utterances": utterance},
                "$inc": {"utteranceCount": 1},
            },
        )

    async def get_recent_utterances(
        self,
        room_code: str,
        limit: int = 80,
    ) -> List[Dict[str, Any]]:
        doc = await self.col.find_one(
            {"roomCode": room_code.strip().lower()},
            {"_id": 0, "utterances": {"$slice": -limit}},
        )
        if not doc:
            return []
        return list(doc.get("utterances") or [])

    async def end_room(self, room_code: str) -> Optional[MeetingRoomRecord]:
        norm = room_code.strip().lower()
        now = utc_now().isoformat()
        await self.col.update_one(
            {"roomCode": norm},
            {"$set": {"active": False, "endedAt": now}},
        )
        room = await self.get_by_code(norm)
        if room:
            await self.session_repo.end_session(room.sessionId)
        return room

    async def delete_room(self, room_code: str) -> bool:
        norm = room_code.strip().lower()
        room = await self.get_by_code(norm)
        res = await self.col.delete_one({"roomCode": norm})
        if room:
            await self.session_repo.delete_session(room.sessionId)
        return res.deleted_count > 0
