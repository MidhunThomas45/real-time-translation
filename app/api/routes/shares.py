from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.database import get_db
from app.models.schemas import ShareCreateRequest, ShareUnlockRequest
from app.repositories.session_repo import SessionRepository
from app.repositories.share_repo import ShareRepository

router = APIRouter(tags=["Shared Meeting Links"])


@router.post("/sessions/{session_id}/shares", status_code=201)
async def create_session_share(
    session_id: str,
    req: ShareCreateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    session = await SessionRepository(db).get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    if req.scope == "notes" and not session.notes:
        raise HTTPException(
            status_code=400,
            detail="Cannot create a notes-only share before meeting notes are generated.",
        )
    if not session.notes and not session.lines:
        raise HTTPException(
            status_code=400,
            detail="Cannot share an empty session with no transcript lines or notes.",
        )
    return await ShareRepository(db).create_share(session, req)


@router.get("/shares/{share_id}")
async def read_shared_session(
    share_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    res = await ShareRepository(db).read_share(share_id)
    status = res.get("status")
    if status == "not_found":
        raise HTTPException(status_code=404, detail="Shared link not found or revoked.")
    if status == "expired":
        raise HTTPException(status_code=410, detail="Shared link has expired.")
    if status == "locked":
        raise HTTPException(status_code=429, detail="Too many wrong password attempts.")
    return res


@router.post("/shares/{share_id}/unlock")
async def unlock_shared_session(
    share_id: str,
    req: ShareUnlockRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    res = await ShareRepository(db).read_share(share_id, password=req.password)
    status = res.get("status")
    if status == "not_found":
        raise HTTPException(status_code=404, detail="Shared link not found or revoked.")
    if status == "expired":
        raise HTTPException(status_code=410, detail="Shared link has expired.")
    if status == "locked":
        raise HTTPException(status_code=429, detail="Too many wrong password attempts.")
    if status in ("password_required", "wrong_password"):
        raise HTTPException(status_code=401, detail="Invalid password for shared link.")
    return res


@router.delete("/shares/{share_id}")
async def revoke_shared_session(
    share_id: str,
    x_manage_token: Optional[str] = Header(default=None, alias="X-Manage-Token"),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    if not x_manage_token:
        raise HTTPException(status_code=401, detail="Missing X-Manage-Token header.")
    outcome = await ShareRepository(db).revoke_share(share_id, x_manage_token)
    if outcome == "not_found":
        raise HTTPException(status_code=404, detail="Share not found.")
    if outcome == "forbidden":
        raise HTTPException(status_code=403, detail="Invalid manage token.")
    return {"id": share_id, "status": "revoked"}
