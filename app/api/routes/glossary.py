from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.database import get_db
from app.models.schemas import GlossaryCreateRequest, GlossaryEntry
from app.repositories.glossary_repo import GlossaryRepository

router = APIRouter(prefix="/glossary", tags=["Glossary & Vocabulary"])


@router.post("", response_model=GlossaryEntry, status_code=201)
async def create_glossary_entry(
    req: GlossaryCreateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> GlossaryEntry:
    repo = GlossaryRepository(db)
    return await repo.create(req)


@router.get("", response_model=List[GlossaryEntry])
async def list_glossary_entries(
    sessionId: Optional[str] = Query(default=None),
    includeGlobal: bool = Query(default=True),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> List[GlossaryEntry]:
    repo = GlossaryRepository(db)
    return await repo.list_entries(session_id=sessionId, include_global=includeGlobal)


@router.delete("/{glossary_id}")
async def delete_glossary_entry(
    glossary_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = GlossaryRepository(db)
    deleted = await repo.delete(glossary_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Glossary entry not found.")
    return {"deleted": True, "id": glossary_id}
