from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import get_settings
from app.core.database import db_manager, get_db
from app.core.security import require_admin
from app.models.schemas import (
    AdminUserCreateRequest,
    AdminUserUpdateRequest,
    PlatformSettingsModel,
    UserPublic,
)
from app.repositories.meeting_repo import MeetingRepository
from app.repositories.session_repo import SessionRepository
from app.repositories.user_repo import EmailAlreadyExistsError, UserRepository
from app.services.meeting_hub import meeting_hub

router = APIRouter(prefix="/admin", tags=["Admin Control Panel"])


async def _load_platform_settings(db: AsyncIOMotorDatabase) -> PlatformSettingsModel:
    doc = await db["platform_settings"].find_one({"id": "global"}, {"_id": 0})
    if not doc:
        return PlatformSettingsModel()
    return PlatformSettingsModel.model_validate(doc)


@router.get("/overview")
async def admin_overview(
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    settings = get_settings()
    total_users = await db["users"].count_documents({})
    admin_users = await db["users"].count_documents({"role": "admin"})
    total_meetings = await db["meetings"].count_documents({})
    total_sessions = await db["sessions"].count_documents({})
    total_glossary = await db["glossaries"].count_documents({})
    total_logs = await db["translation_logs"].count_documents({})
    total_shares = await db["shares"].count_documents({})

    # Compute average translation latency from recent 100 logs
    recent_logs = await (
        db["translation_logs"]
        .find({}, {"latencyMs": 1, "_id": 0})
        .sort("createdAt", -1)
        .limit(100)
        .to_list(length=100)
    )
    latencies = [float(x["latencyMs"]) for x in recent_logs if isinstance(x.get("latencyMs"), (int, float))]
    avg_latency_ms = round(sum(latencies) / len(latencies), 1) if latencies else 0.0

    live_stats = meeting_hub.total_live_stats()
    mongo_health = await db_manager.ping()
    platform_cfg = await _load_platform_settings(db)

    return {
        "metrics": {
            "totalUsers": total_users,
            "adminUsers": admin_users,
            "totalMeetings": total_meetings,
            "activeLiveRooms": live_stats["activeLiveRooms"],
            "liveParticipants": live_stats["liveParticipants"],
            "totalSessions": total_sessions,
            "totalGlossaryTerms": total_glossary,
            "totalTranslations": total_logs,
            "totalShares": total_shares,
            "avgLatencyMs": avg_latency_ms,
        },
        "system": {
            "appName": settings.app_name,
            "env": settings.app_env,
            "database": mongo_health,
            "models": {
                "fastModel": settings.gemini_fast_model,
                "audioModel": settings.gemini_audio_model,
                "ttsModel": settings.gemini_tts_model,
                "ttsHqModel": settings.gemini_tts_hq_model,
            },
        },
        "platformSettings": platform_cfg.model_dump(mode="json"),
    }


@router.get("/users", response_model=List[UserPublic])
async def admin_list_users(
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> List[UserPublic]:
    return await UserRepository(db).list_users(search=search, limit=limit)


@router.post("/users", response_model=UserPublic, status_code=status.HTTP_201_CREATED)
async def admin_create_user(
    req: AdminUserCreateRequest,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> UserPublic:
    repo = UserRepository(db)
    try:
        return await repo.create_user(
            username=req.username,
            email=req.email,
            password=req.password,
            preferred_language=req.preferredLanguage,
            role=req.role,
        )
    except EmailAlreadyExistsError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )


@router.patch("/users/{user_id}", response_model=UserPublic)
async def admin_update_user(
    user_id: str,
    req: AdminUserUpdateRequest,
    admin_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> UserPublic:
    if user_id == admin_user["id"] and req.isActive is False:
        raise HTTPException(status_code=400, detail="You cannot suspend your own admin account.")
    if user_id == admin_user["id"] and req.role == "user":
        raise HTTPException(status_code=400, detail="You cannot demote your own admin account.")
    updated = await UserRepository(db).update_user(user_id, req)
    if not updated:
        raise HTTPException(status_code=404, detail="User not found.")
    return updated


@router.delete("/users/{user_id}")
async def admin_delete_user(
    user_id: str,
    admin_user: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    if user_id == admin_user["id"]:
        raise HTTPException(status_code=400, detail="You cannot delete your own admin account.")
    deleted = await UserRepository(db).delete_user(user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="User not found.")
    return {"deleted": True, "id": user_id}


@router.get("/meetings")
async def admin_list_all_meetings(
    limit: int = Query(default=100, ge=1, le=300),
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = MeetingRepository(db)
    rooms = await repo.list_rooms(user_id=None, limit=limit)
    for r in rooms:
        r.activeParticipants = meeting_hub.list_participants(r.roomCode)
    return {"count": len(rooms), "meetings": [r.model_dump(mode="json") for r in rooms]}


@router.post("/meetings/{room_code}/end")
async def admin_force_end_meeting(
    room_code: str,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = MeetingRepository(db)
    room = await repo.end_room(room_code)
    if not room:
        raise HTTPException(status_code=404, detail="Meeting room not found.")
    await meeting_hub.broadcast(
        room_code,
        {"type": "meeting_ended", "roomCode": room.roomCode, "reason": "Ended by administrator"},
    )
    return {"ended": True, "roomCode": room.roomCode}


@router.delete("/meetings/{room_code}")
async def admin_delete_meeting(
    room_code: str,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    await meeting_hub.broadcast(room_code, {"type": "meeting_ended", "roomCode": room_code})
    deleted = await MeetingRepository(db).delete_room(room_code)
    if not deleted:
        raise HTTPException(status_code=404, detail="Meeting room not found.")
    return {"deleted": True, "roomCode": room_code}


@router.get("/sessions")
async def admin_list_all_sessions(
    limit: int = Query(default=100, ge=1, le=300),
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    items = await SessionRepository(db).list_sessions(limit=limit, user_id=None)
    return {"count": len(items), "sessions": items}


@router.delete("/sessions/{session_id}")
async def admin_delete_session(
    session_id: str,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    deleted = await SessionRepository(db).delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "id": session_id}


@router.get("/logs")
async def admin_list_translation_logs(
    limit: int = Query(default=80, ge=1, le=300),
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    docs = await (
        db["translation_logs"]
        .find({}, {"_id": 0})
        .sort("createdAt", -1)
        .limit(limit)
        .to_list(length=limit)
    )
    return {"count": len(docs), "logs": docs}


@router.delete("/logs")
async def admin_clear_translation_logs(
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    res = await db["translation_logs"].delete_many({})
    return {"cleared": res.deleted_count}


@router.get("/settings", response_model=PlatformSettingsModel)
async def admin_get_platform_settings(
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> PlatformSettingsModel:
    return await _load_platform_settings(db)


@router.patch("/settings", response_model=PlatformSettingsModel)
async def admin_update_platform_settings(
    req: PlatformSettingsModel,
    _admin: Dict[str, Any] = Depends(require_admin),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> PlatformSettingsModel:
    doc = {"id": "global", **req.model_dump(mode="json")}
    await db["platform_settings"].replace_one({"id": "global"}, doc, upsert=True)
    return req
