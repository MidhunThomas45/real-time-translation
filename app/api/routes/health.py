from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter

from app.core.config import SUPPORTED_LANGUAGES, get_settings
from app.core.database import db_manager
from app.services.gemini_service import gemini_service

router = APIRouter(tags=["System & Health"])


@router.get("/health")
async def health_check() -> Dict[str, Any]:
    settings = get_settings()
    mongo_status = await db_manager.ping()
    return {
        "status": "ok" if mongo_status.get("ok") else "degraded",
        "app": settings.app_name,
        "primaryLanguages": settings.primary_language_list,
        "defaultTargetLang": settings.default_target_lang,
        "database": mongo_status,
    }


@router.get("/health/ai-check")
async def ai_check() -> Dict[str, Any]:
    """
    Mirrors Cicada's AICheck: verifies both MongoDB and live Gemini translation readiness
    without exposing API keys or secrets.
    """
    settings = get_settings()
    mongo_status = await db_manager.ping()
    gemini_status = await gemini_service.check_health()
    return {
        "ok": bool(mongo_status.get("ok") and gemini_status.get("ok")),
        "database": mongo_status,
        "gemini": gemini_status,
        "primaryLanguages": settings.primary_language_list,
    }


@router.get("/languages")
async def list_languages() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "primaryPair": settings.primary_language_list,
        "defaultSourceLang": settings.default_source_lang,
        "defaultTargetLang": settings.default_target_lang,
        "count": len(SUPPORTED_LANGUAGES),
        "languages": SUPPORTED_LANGUAGES,
    }
