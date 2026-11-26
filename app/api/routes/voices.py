from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from fastapi import APIRouter, HTTPException, Query

from app.models.schemas import VoiceDesignCreateRequest, VoicePreviewRequest
from app.services.speech_service import speech_service

router = APIRouter(prefix="/voices", tags=["Gemini Voices & Custom Voice Design"])


@router.get("")
async def list_gemini_voices(
    language: Optional[str] = Query(
        default=None,
        description="Filter voices by language code (e.g. 'ja', 'en', 'ko', 'zh').",
    ),
    gender: Optional[Literal["female", "male", "neutral"]] = Query(default=None),
    voiceType: Literal["all", "prebuilt", "prompted", "replicated"] = Query(default="all"),
    includeCatalog: bool = Query(
        default=True,
        description="Include live Gemini Extended Voice Library alongside curated featured voices.",
    ),
) -> Dict[str, Any]:
    """
    Lists available Gemini TTS voices (`Kore`, `Puck`, `Aoede`, `Charon`, `Zephyr`, `Fenrir`,
    native `ja-jp-*` / `en-us-*` catalog voices, and custom Voice Design personas).
    """
    return await speech_service.list_voices(
        language=language,
        gender=gender,
        voice_type=voiceType,
        include_catalog=includeCatalog,
    )


@router.post("/preview")
async def preview_gemini_voice(req: VoicePreviewRequest) -> Dict[str, Any]:
    """Synthesizes a live audio preview (`audio/wav`) for any selected Gemini voice."""
    return await speech_service.preview_voice(
        voice=req.voice,
        language=req.language,
        text=req.text,
        style=req.style,
        high_quality=req.highQuality,
    )


@router.post("/design", status_code=201)
async def design_custom_gemini_voice(req: VoiceDesignCreateRequest) -> Dict[str, Any]:
    """
    Creates a persistent custom vocal persona (`voice_...`) via Gemini Voice Design
    (`gemini-3.8-flash-tts`) from a natural-language description and returns preview audio.
    """
    try:
        return await speech_service.create_designed_voice(
            display_name=req.displayName,
            prompt=req.prompt,
            gender=req.gender,
            language_code=req.languageCode,
            store=req.store,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Voice design failed: {exc}")


@router.delete("/{voice_id}")
async def delete_custom_gemini_voice(voice_id: str) -> Dict[str, Any]:
    try:
        return await speech_service.delete_voice(voice_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Delete voice failed: {exc}")
