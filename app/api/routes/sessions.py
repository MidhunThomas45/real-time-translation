from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.config import get_settings
from app.core.database import get_db
from app.core.security import get_optional_current_user
from app.models.schemas import (
    AddUtteranceRequest,
    ApplyFixRequest,
    GenerateNotesRequest,
    JapaneseMetadata,
    JapaneseOptions,
    LineFix,
    MeetingNotes,
    SessionCreateRequest,
    SessionRecord,
    SessionUpdateRequest,
    TranscriptLine,
)
from app.repositories.glossary_repo import GlossaryRepository
from app.repositories.session_repo import SessionRepository
from app.services.export_service import ExportService
from app.services.gemini_service import gemini_service
from app.services.speech_service import wrap_pcm16_as_wav
from app.services.ws_manager import ws_manager

router = APIRouter(prefix="/sessions", tags=["Sessions, Transcripts & Meeting Notes"])


async def _background_refresh_notes(session_id: str, db: AsyncIOMotorDatabase) -> None:
    lock = ws_manager.get_notes_lock(session_id)
    if lock.locked():
        return
    async with lock:
        try:
            session_repo = SessionRepository(db)
            session = await session_repo.get_session(session_id)
            if not session or not session.lines:
                return
            glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
            notes, voice_guesses = await gemini_service.generate_meeting_notes(
                session, final=False, glossary=glossary
            )
            saved_notes = await session_repo.save_notes(
                session_id, notes, voice_guesses=voice_guesses
            )
            if saved_notes:
                await ws_manager.broadcast(
                    session_id,
                    {
                        "type": "notes_updated",
                        "sessionId": session_id,
                        "notes": saved_notes.model_dump(mode="json"),
                    },
                )
        except Exception:
            pass


@router.post("", response_model=SessionRecord, status_code=201)
async def create_session(
    req: SessionCreateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
) -> SessionRecord:
    uid = current_user["id"] if current_user else None
    return await SessionRepository(db).create_session(req, user_id=uid)


@router.get("")
async def list_sessions(
    limit: int = Query(default=50, ge=1, le=200),
    skip: int = Query(default=0, ge=0),
    activeOnly: bool = Query(default=False),
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    uid = current_user["id"] if current_user else None
    items = await SessionRepository(db).list_sessions(
        limit=limit, skip=skip, active_only=activeOnly, user_id=uid
    )
    return {"count": len(items), "sessions": items}


@router.post("/import", response_model=SessionRecord, status_code=201)
async def import_cicada_session(
    file: UploadFile = File(...),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SessionRecord:
    """Imports an external Cicada `session.json` file directly into local MongoDB."""
    raw = await file.read()
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid Cicada JSON: {exc}")
    return await SessionRepository(db).import_cicada_record(payload)


@router.get("/{session_id}", response_model=SessionRecord)
async def get_session(
    session_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SessionRecord:
    session = await SessionRepository(db).get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@router.patch("/{session_id}", response_model=SessionRecord)
async def update_session(
    session_id: str,
    req: SessionUpdateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SessionRecord:
    updated = await SessionRepository(db).update_session(session_id, req)
    if not updated:
        raise HTTPException(status_code=404, detail="Session not found.")
    await ws_manager.broadcast(
        session_id,
        {
            "type": "session_updated",
            "sessionId": session_id,
            "targetLang": updated.targetLang,
            "japaneseOptions": updated.japaneseOptions.model_dump(mode="json"),
        },
    )
    return updated


@router.post("/{session_id}/end", response_model=SessionRecord)
async def end_session(
    session_id: str,
    generateFinalNotes: bool = Query(default=True),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SessionRecord:
    repo = SessionRepository(db)
    session = await repo.end_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if generateFinalNotes and session.lines:
        glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
        notes, voice_guesses = await gemini_service.generate_meeting_notes(
            session, final=True, glossary=glossary
        )
        await repo.save_notes(session_id, notes, voice_guesses=voice_guesses)
        session = await repo.get_session(session_id)  # type: ignore[assignment]

    await ws_manager.broadcast(
        session_id, {"type": "session_ended", "sessionId": session_id}
    )
    return session  # type: ignore[return-value]


@router.delete("/{session_id}")
async def delete_session(
    session_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    deleted = await SessionRepository(db).delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"deleted": True, "id": session_id}


@router.post("/{session_id}/lines", response_model=TranscriptLine, status_code=201)
async def add_session_utterance(
    session_id: str,
    req: AddUtteranceRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> TranscriptLine:
    repo = SessionRepository(db)
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    dst_lang = req.targetLang or session.targetLang
    primary_pair = (
        (session.primaryLangs[0], session.primaryLangs[1])
        if len(session.primaryLangs) >= 2
        else ("ja", "en")
    )

    dst_text: Optional[str] = None
    det_src = req.sourceLang if req.sourceLang != "auto" else "en"
    fixes: List[LineFix] = []
    ja_meta = None

    if req.autoTranslate:
        glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
        trans = await gemini_service.translate_text(
            req.text,
            source_lang=req.sourceLang if req.sourceLang != "auto" else session.sourceLang,
            target_lang=dst_lang,
            partial=False,
            japanese_options=session.japaneseOptions,
            context_lines=session.lines[-6:],
            glossary=glossary,
            primary_pair=primary_pair,
            detect_fixes=req.detectFixes,
        )
        dst_text = trans.translatedText
        det_src = trans.detectedSourceLang
        dst_lang = trans.targetLang
        fixes = trans.fixes
        ja_meta = trans.jaMeta

    line = await repo.append_line(
        session_id,
        src=req.text,
        src_lang=det_src,
        dst=dst_text,
        dst_lang=dst_lang,
        speaker=req.speaker,
        via=req.via,
        voice=req.voice,
        t=req.t,
        fixes=fixes,
        ja_meta=ja_meta,
    )
    if not line:
        raise HTTPException(status_code=404, detail="Session not found.")

    await ws_manager.broadcast(
        session_id,
        {
            "type": "line_added",
            "sessionId": session_id,
            "line": line.model_dump(mode="json", by_alias=True),
        },
    )

    settings = get_settings()
    total_lines = len(session.lines) + 1
    covered = session.notes.covered if session.notes else 0
    if total_lines - covered >= settings.auto_notes_line_interval:
        asyncio.create_task(_background_refresh_notes(session_id, db))

    return line


@router.post("/{session_id}/audio")
async def add_session_audio_utterance(
    session_id: str,
    file: UploadFile = File(...),
    speaker: str = Form(default="them"),
    sampleRate: int = Form(default=16000),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = SessionRepository(db)
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload.")

    mime_type = file.content_type or "audio/wav"
    fname = (file.filename or "").lower()
    if mime_type in ("application/octet-stream", "audio/pcm", "audio/raw") or fname.endswith(".pcm"):
        raw_bytes = wrap_pcm16_as_wav(raw_bytes, sample_rate=sampleRate)
        mime_type = "audio/wav"

    glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
    primary_pair = (
        (session.primaryLangs[0], session.primaryLangs[1])
        if len(session.primaryLangs) >= 2
        else ("ja", "en")
    )
    asr = await gemini_service.transcribe_and_translate_audio(
        raw_bytes,
        mime_type=mime_type,
        source_lang=session.sourceLang,
        target_lang=session.targetLang,
        japanese_options=session.japaneseOptions,
        context_lines=session.lines[-6:],
        glossary=glossary,
        primary_pair=primary_pair,
    )
    if asr.get("isSilence") or not asr.get("transcript"):
        return {"isSilence": True, "line": None, "latencyMs": asr.get("latencyMs", 0.0)}

    fixes = [
        LineFix(**{"from": f["from"], "to": f["to"], "ask": True if f.get("ask") else None})
        for f in (asr.get("fixes") or [])
        if f.get("from") and f.get("to")
    ]
    ja_meta = (
        JapaneseMetadata.model_validate(asr["jaMeta"])
        if asr.get("jaMeta")
        else None
    )
    line = await repo.append_line(
        session_id,
        src=asr["transcript"],
        src_lang=asr.get("detectedSourceLang") or "en",
        dst=asr.get("translatedText"),
        dst_lang=asr.get("targetLang") or session.targetLang,
        speaker=speaker,
        via="upload",
        fixes=fixes,
        ja_meta=ja_meta,
    )
    if line:
        await ws_manager.broadcast(
            session_id,
            {
                "type": "line_added",
                "sessionId": session_id,
                "line": line.model_dump(mode="json", by_alias=True),
            },
        )
    return {
        "isSilence": False,
        "line": line.model_dump(mode="json", by_alias=True) if line else None,
        "latencyMs": asr.get("latencyMs", 0.0),
    }


@router.post("/{session_id}/fixes")
async def apply_session_fix(
    session_id: str,
    req: ApplyFixRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    """
    Mirrors Cicada's Correction + LiveFixes:
    Applies/confirms/rejects ASR corrections on one line or batch-across the entire session,
    saves undo history, auto-learns into Glossary, and optionally re-translates modified lines.
    """
    repo = SessionRepository(db)
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    modified = await repo.apply_fix_and_snapshot(
        session_id,
        line_id=req.lineId,
        from_text=req.fromText,
        to_text=req.toText,
        action=req.action,
        apply_all=req.applyAll,
    )

    glossary_repo = GlossaryRepository(db)
    if req.action in ("apply", "confirm") and req.fromText and req.toText:
        await glossary_repo.upsert_from_fix(
            from_text=req.fromText,
            to_text=req.toText,
            source_lang=modified[0].srcLang if modified else "ja",
            target_lang=session.targetLang,
            session_id=session_id,
        )

    if req.retranslate and modified and req.action != "reject":
        glossary = await glossary_repo.list_entries(session_id=session_id)
        updates_by_id: Dict[str, Dict[str, Any]] = {}
        for line in modified:
            retrans = await gemini_service.translate_text(
                line.shown,
                source_lang=line.srcLang,
                target_lang=line.dstLang or session.targetLang,
                partial=False,
                japanese_options=session.japaneseOptions,
                glossary=glossary,
                detect_fixes=False,
            )
            line.dst = retrans.translatedText
            updates_by_id[line.id] = {
                "dst": retrans.translatedText,
                "dstLang": retrans.targetLang,
            }
        await repo.update_line_translations(session_id, updates_by_id)

    payload = {
        "sessionId": session_id,
        "modifiedCount": len(modified),
        "lines": [l.model_dump(mode="json", by_alias=True) for l in modified],
    }
    if modified:
        await ws_manager.broadcast(
            session_id, {"type": "fixes_applied", **payload}
        )
    return payload


@router.post("/{session_id}/fixes/undo", response_model=SessionRecord)
async def undo_session_fix(
    session_id: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> SessionRecord:
    restored = await SessionRepository(db).undo_last_fix(session_id)
    if not restored:
        raise HTTPException(status_code=404, detail="Session not found.")
    await ws_manager.broadcast(
        session_id, {"type": "fixes_undone", "sessionId": session_id}
    )
    return restored


@router.get("/{session_id}/search")
async def search_session_transcript(
    session_id: str,
    q: str = Query(..., min_length=1, description="Search term (supports JA Kana/Kanji/Romaji & homophones)."),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = SessionRepository(db)
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
    extra_terms = [g.model_dump(mode="json") for g in glossary]
    return await repo.search_session_lines(session_id, q, extra_glossary=extra_terms)


@router.post("/{session_id}/notes", response_model=MeetingNotes)
async def generate_session_notes(
    session_id: str,
    req: GenerateNotesRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> MeetingNotes:
    repo = SessionRepository(db)
    session = await repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    glossary = await GlossaryRepository(db).list_entries(session_id=session_id)
    notes, voice_guesses = await gemini_service.generate_meeting_notes(
        session,
        notes_lang=req.language,
        final=req.final,
        glossary=glossary,
    )
    saved = await repo.save_notes(session_id, notes, voice_guesses=voice_guesses)
    if not saved:
        raise HTTPException(status_code=404, detail="Session not found.")

    await ws_manager.broadcast(
        session_id,
        {
            "type": "notes_updated",
            "sessionId": session_id,
            "notes": saved.model_dump(mode="json"),
        },
    )
    return saved


@router.get("/{session_id}/export")
async def export_session(
    session_id: str,
    format: Literal["cicada", "markdown", "srt", "vtt"] = Query(default="cicada"),
    bilingual: bool = Query(default=True),
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Response:
    session = await SessionRepository(db).get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    if format == "cicada":
        return Response(
            content=ExportService.to_cicada_json(session),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}.session.json"'},
        )
    if format == "markdown":
        return Response(
            content=ExportService.to_markdown(session),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}.md"'},
        )
    if format == "srt":
        return Response(
            content=ExportService.to_srt(session, bilingual=bilingual),
            media_type="application/x-subrip; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{session_id}.srt"'},
        )
    return Response(
        content=ExportService.to_vtt(session, bilingual=bilingual),
        media_type="text/vtt; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{session_id}.vtt"'},
    )
