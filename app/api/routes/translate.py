from __future__ import annotations

import json
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import get_settings
from app.core.database import get_db
from app.models.schemas import (
    BatchTranslateRequest,
    JapaneseMetadata,
    JapaneseOptions,
    LineFix,
    SpeakInterpretRequest,
    TranslateTextRequest,
    TranslateTextResponse,
    utc_now,
)
from app.repositories.glossary_repo import GlossaryRepository
from app.repositories.session_repo import SessionRepository
from app.services.gemini_service import gemini_service
from app.services.speech_service import speech_service, wrap_pcm16_as_wav
from app.services.ws_manager import ws_manager

router = APIRouter(prefix="/translate", tags=["Real-Time Translation & Interpreting"])


@router.post("", response_model=TranslateTextResponse)
async def translate_text_endpoint(
    req: TranslateTextRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> TranslateTextResponse:
    settings = get_settings()
    glossary_repo = GlossaryRepository(db)
    glossary = await glossary_repo.list_entries(session_id=req.sessionId, include_global=True)

    context_lines = []
    primary_pair = tuple(settings.primary_language_list[:2])  # type: ignore[assignment]
    if len(primary_pair) < 2:
        primary_pair = ("ja", "en")

    if req.sessionId:
        session_repo = SessionRepository(db)
        session = await session_repo.get_session(req.sessionId)
        if session:
            context_lines = session.lines[-6:]
            if len(session.primaryLangs) >= 2:
                primary_pair = (session.primaryLangs[0], session.primaryLangs[1])

    result = await gemini_service.translate_text(
        req.text,
        source_lang=req.sourceLang,
        target_lang=req.targetLang,
        partial=req.partial,
        japanese_options=req.japaneseOptions,
        context_lines=context_lines,
        glossary=glossary,
        primary_pair=primary_pair,  # type: ignore[arg-type]
    )

    if not req.partial:
        await db["translation_logs"].insert_one(
            {
                "sessionId": req.sessionId,
                "sourceText": result.sourceText,
                "translatedText": result.translatedText,
                "detectedSourceLang": result.detectedSourceLang,
                "targetLang": result.targetLang,
                "latencyMs": result.latencyMs,
                "createdAt": utc_now().isoformat(),
            }
        )
    return result


@router.post("/stream")
async def stream_translate_endpoint(req: TranslateTextRequest) -> StreamingResponse:
    """Streams token-by-token translation deltas via Server-Sent Events (SSE)."""
    settings = get_settings()
    p_list = settings.primary_language_list
    primary_pair = (p_list[0], p_list[1]) if len(p_list) >= 2 else ("ja", "en")

    async def event_gen():
        async for event in gemini_service.stream_translate_text(
            req.text,
            source_lang=req.sourceLang,
            target_lang=req.targetLang,
            japanese_options=req.japaneseOptions,
            primary_pair=primary_pair,
        ):
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@router.post("/batch")
async def batch_translate_endpoint(
    req: BatchTranslateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    settings = get_settings()
    p_list = settings.primary_language_list
    primary_pair = (p_list[0], p_list[1]) if len(p_list) >= 2 else ("ja", "en")
    glossary = await GlossaryRepository(db).list_entries(session_id=req.sessionId)
    results = await gemini_service.batch_translate(
        req.items,
        target_lang=req.targetLang,
        japanese_options=req.japaneseOptions,
        glossary=glossary,
        primary_pair=primary_pair,
    )
    return {"count": len(results), "results": results}


@router.post("/audio")
async def translate_audio_endpoint(
    file: UploadFile = File(...),
    sourceLang: str = Form(default="auto"),
    targetLang: str = Form(default="ja"),
    sessionId: Optional[str] = Form(default=None),
    speaker: str = Form(default="them"),
    sampleRate: int = Form(default=16000),
    registerStyle: str = Form(default="polite"),
    synthesizeTts: bool = Form(default=False),
    voice: Optional[str] = Form(default=None),
    voiceStyle: Optional[str] = Form(default=None),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    """
    Multimodal speech-to-text + language detection + Japanese/English translation from uploaded audio.
    Optionally appends to an active session and synthesizes translated speech audio.
    """
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    mime_type = file.content_type or "audio/wav"
    fname = (file.filename or "").lower()
    if mime_type in ("application/octet-stream", "audio/pcm", "audio/raw") or fname.endswith(".pcm"):
        raw_bytes = wrap_pcm16_as_wav(raw_bytes, sample_rate=sampleRate)
        mime_type = "audio/wav"
    elif fname.endswith(".mp3"):
        mime_type = "audio/mpeg"
    elif fname.endswith(".webm"):
        mime_type = "audio/webm"
    elif fname.endswith(".ogg"):
        mime_type = "audio/ogg"

    opts = JapaneseOptions(
        register_style=registerStyle if registerStyle in ("polite", "keigo", "casual", "literal", "natural") else "polite"  # type: ignore[arg-type]
    )
    glossary = await GlossaryRepository(db).list_entries(session_id=sessionId)
    context_lines = []
    session_repo = SessionRepository(db)
    session = None
    if sessionId:
        session = await session_repo.get_session(sessionId)
        if session:
            context_lines = session.lines[-6:]

    asr_res = await gemini_service.transcribe_and_translate_audio(
        raw_bytes,
        mime_type=mime_type,
        source_lang=sourceLang,
        target_lang=targetLang,
        japanese_options=opts,
        context_lines=context_lines,
        glossary=glossary,
    )

    saved_line = None
    if not asr_res.get("isSilence") and asr_res.get("transcript") and sessionId:
        fixes = [
            LineFix(**{"from": f["from"], "to": f["to"], "ask": True if f.get("ask") else None})
            for f in (asr_res.get("fixes") or [])
            if f.get("from") and f.get("to")
        ]
        ja_meta = (
            JapaneseMetadata.model_validate(asr_res["jaMeta"])
            if asr_res.get("jaMeta")
            else None
        )
        saved_line = await session_repo.append_line(
            sessionId,
            src=asr_res["transcript"],
            src_lang=asr_res.get("detectedSourceLang") or "en",
            dst=asr_res.get("translatedText"),
            dst_lang=asr_res.get("targetLang") or targetLang,
            speaker=speaker,
            via="upload",
            fixes=fixes,
            ja_meta=ja_meta,
        )
        if saved_line:
            await ws_manager.broadcast(
                sessionId,
                {
                    "type": "line_added",
                    "sessionId": sessionId,
                    "line": saved_line.model_dump(mode="json", by_alias=True),
                },
            )

    tts_payload = None
    if synthesizeTts and asr_res.get("translatedText"):
        effective_voice = voice or (session.ttsVoice if session else None)
        effective_style = voiceStyle or (session.ttsStyle if session else None)
        tts_payload = await speech_service.synthesize_speech(
            asr_res["translatedText"],
            lang_code=asr_res.get("targetLang") or targetLang,
            voice=effective_voice,
            style=effective_style,
            register_style=opts.register_style,
        )

    return {
        **asr_res,
        "line": saved_line.model_dump(mode="json", by_alias=True) if saved_line else None,
        "tts": tts_payload,
    }


@router.post("/speak")
async def speak_interpret_endpoint(
    req: SpeakInterpretRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    """
    Mirrors Cicada's Hold-to-Talk SpeakEngine:
    Translates user speech into the counterpart's language (never outputting untranslated speech)
    and synthesizes neural TTS audio ready for virtual mic / call playback.
    """
    glossary = await GlossaryRepository(db).list_entries(session_id=req.sessionId)
    context_lines = []
    session = None
    session_repo = SessionRepository(db)
    if req.sessionId:
        session = await session_repo.get_session(req.sessionId)
        if session:
            context_lines = session.lines[-6:]

    trans = await gemini_service.translate_text(
        req.text,
        source_lang=req.sourceLang,
        target_lang=req.targetLang,
        partial=False,
        japanese_options=req.japaneseOptions,
        context_lines=context_lines,
        glossary=glossary,
    )
    if not trans.translatedText:
        raise HTTPException(
            status_code=422,
            detail="Translation returned empty output; refusing to speak untranslated text.",
        )

    saved_line = None
    if req.sessionId:
        saved_line = await session_repo.append_line(
            req.sessionId,
            src=req.text,
            src_lang=trans.detectedSourceLang,
            dst=trans.translatedText,
            dst_lang=trans.targetLang,
            speaker="me",
            via="mic",
            fixes=trans.fixes,
            ja_meta=trans.jaMeta,
        )
        if saved_line:
            await ws_manager.broadcast(
                req.sessionId,
                {
                    "type": "line_added",
                    "sessionId": req.sessionId,
                    "line": saved_line.model_dump(mode="json", by_alias=True),
                },
            )

    tts = None
    if req.synthesizeAudio:
        effective_voice = req.voice or (session.ttsVoice if session else None)
        effective_style = req.voiceStyle or (session.ttsStyle if session else None)
        tts = await speech_service.synthesize_speech(
            trans.translatedText,
            lang_code=trans.targetLang,
            voice=effective_voice,
            gender=req.voiceGender,
            style=effective_style,
            register_style=req.japaneseOptions.register_style,
            high_quality=req.highQualityTts,
        )

    return {
        "translation": trans.model_dump(mode="json", by_alias=True),
        "line": saved_line.model_dump(mode="json", by_alias=True) if saved_line else None,
        "tts": tts,
    }
