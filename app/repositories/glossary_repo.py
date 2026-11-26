from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.japanese import normalize_lang_code
from app.models.schemas import GlossaryCreateRequest, GlossaryEntry, utc_now


class GlossaryRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.col = db["glossaries"]

    async def create(self, req: GlossaryCreateRequest) -> GlossaryEntry:
        entry = GlossaryEntry(
            id=f"gls_{uuid.uuid4().hex[:12]}",
            term=req.term.strip(),
            sourceLang=normalize_lang_code(req.sourceLang, default="ja"),
            targetLang=normalize_lang_code(req.targetLang, default="en"),
            translation=req.translation.strip(),
            reading=req.reading.strip() if req.reading else None,
            heard=[h.strip() for h in req.heard if h.strip()],
            note=req.note.strip(),
            sessionId=req.sessionId,
            priority=req.priority,
            createdAt=utc_now(),
        )
        doc = entry.model_dump(mode="json")
        await self.col.insert_one(doc)
        return entry

    async def upsert_from_fix(
        self,
        from_text: str,
        to_text: str,
        source_lang: str = "ja",
        target_lang: str = "en",
        session_id: Optional[str] = None,
    ) -> Optional[GlossaryEntry]:
        clean_from = from_text.strip()
        clean_to = to_text.strip()
        if not clean_from or not clean_to or clean_from == clean_to:
            return None
        existing = await self.col.find_one(
            {"term": clean_to, "sessionId": session_id}, {"_id": 0}
        )
        if existing:
            heard = list(existing.get("heard") or [])
            if clean_from not in heard:
                heard.append(clean_from)
                await self.col.update_one(
                    {"id": existing["id"]}, {"$set": {"heard": heard}}
                )
                existing["heard"] = heard
            return GlossaryEntry.model_validate(existing)

        return await self.create(
            GlossaryCreateRequest(
                term=clean_to,
                sourceLang=source_lang,
                targetLang=target_lang,
                heard=[clean_from],
                note="Auto-learned from live correction",
                sessionId=session_id,
                priority=2,
            )
        )

    async def list_entries(
        self,
        session_id: Optional[str] = None,
        include_global: bool = True,
    ) -> List[GlossaryEntry]:
        query: Dict[str, Any]
        if session_id and include_global:
            query = {"$or": [{"sessionId": None}, {"sessionId": session_id}]}
        elif session_id:
            query = {"sessionId": session_id}
        else:
            query = {"sessionId": None}

        cursor = self.col.find(query, {"_id": 0}).sort([("priority", -1), ("createdAt", -1)])
        docs = await cursor.to_list(length=500)
        return [GlossaryEntry.model_validate(d) for d in docs]

    async def get(self, glossary_id: str) -> Optional[GlossaryEntry]:
        doc = await self.col.find_one({"id": glossary_id}, {"_id": 0})
        return GlossaryEntry.model_validate(doc) if doc else None

    async def delete(self, glossary_id: str) -> bool:
        res = await self.col.delete_one({"id": glossary_id})
        return res.deleted_count > 0
