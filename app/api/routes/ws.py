from __future__ import annotations

import asyncio
import base64
import json
import logging
from typing import Any, Dict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import get_settings
from app.core.database import get_db
from app.models.schemas import (
    JapaneseMetadata,
    JapaneseOptions,
    LineFix,
    SessionUpdateRequest,
)
from app.repositories.glossary_repo import GlossaryRepository
from app.repositories.session_repo import SessionRepository
from app.services.gemini_service import gemini_service
from app.services.speech_service import speech_service, wrap_pcm16_as_wav
from app.services.ws_manager import ws_manager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Real-Time WebSocket Streams"])


@router.websocket("/ws/translate")
async def stateless_realtime_translate_ws(websocket: WebSocket) -> None:
    """
    Lightweight stateless WebSocket for ultra-low-latency partial & final translation
    (primarily Japanese <-> English, plus 14 languages) without creating a session first.

    Supported incoming JSON frames:
      - {"type": "ping"}
      - {"type": "config", "sourceLang": "auto", "targetLang": "ja", "japaneseOptions": {...}}
      - {"type": "partial_text", "text": "..."}
      - {"type": "final_text", "text": "...", "stream": false}
      - {"type": "audio_chunk", "audioBase64": "...", "mimeType": "audio/wav", "sampleRate": 16000}
    """
    await websocket.accept()
    settings = get_settings()
    src_lang = settings.default_source_lang
    dst_lang = settings.default_target_lang
    ja_opts = JapaneseOptions()
    p_list = settings.primary_language_list
    primary_pair = (p_list[0], p_list[1]) if len(p_list) >= 2 else ("ja", "en")

    await websocket.send_json(
        {
            "type": "connected",
            "mode": "stateless",
            "sourceLang": src_lang,
            "targetLang": dst_lang,
            "primaryPair": list(primary_pair),
        }
    )

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("bytes"):
                wav_bytes = wrap_pcm16_as_wav(msg["bytes"], sample_rate=16000)
                asr = await gemini_service.transcribe_and_translate_audio(
                    wav_bytes,
                    mime_type="audio/wav",
                    source_lang=src_lang,
                    target_lang=dst_lang,
                    japanese_options=ja_opts,
                    primary_pair=primary_pair,
                )
                await websocket.send_json({"type": "audio_translation", **asr})
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue
            payload: Dict[str, Any] = json.loads(raw_text)
            mtype = payload.get("type")

            if mtype == "ping":
                await websocket.send_json({"type": "pong"})
            elif mtype == "config":
                src_lang = payload.get("sourceLang", src_lang)
                dst_lang = payload.get("targetLang", dst_lang)
                if payload.get("japaneseOptions"):
                    ja_opts = JapaneseOptions.model_validate(payload["japaneseOptions"])
                await websocket.send_json(
                    {
                        "type": "config_ack",
                        "sourceLang": src_lang,
                        "targetLang": dst_lang,
                        "japaneseOptions": ja_opts.model_dump(mode="json"),
                    }
                )
            elif mtype in ("partial_text", "final_text"):
                text_val = str(payload.get("text") or "").strip()
                if not text_val:
                    continue
                is_partial = mtype == "partial_text"
                if payload.get("stream") and not is_partial:
                    async for delta_ev in gemini_service.stream_translate_text(
                        text_val,
                        source_lang=payload.get("sourceLang", src_lang),
                        target_lang=payload.get("targetLang", dst_lang),
                        japanese_options=ja_opts,
                        primary_pair=primary_pair,
                    ):
                        await websocket.send_json(delta_ev)
                else:
                    res = await gemini_service.translate_text(
                        text_val,
                        source_lang=payload.get("sourceLang", src_lang),
                        target_lang=payload.get("targetLang", dst_lang),
                        partial=is_partial,
                        japanese_options=ja_opts,
                        primary_pair=primary_pair,
                    )
                    await websocket.send_json(
                        {
                            "type": "partial_subtitle" if is_partial else "final_subtitle",
                            **res.model_dump(mode="json", by_alias=True),
                        }
                    )
            elif mtype == "audio_chunk":
                b64_data = payload.get("audioBase64") or ""
                if not b64_data:
                    continue
                audio_bytes = base64.b64decode(b64_data)
                mime = payload.get("mimeType") or "audio/wav"
                if mime in ("audio/pcm", "audio/raw", "application/octet-stream"):
                    audio_bytes = wrap_pcm16_as_wav(
                        audio_bytes, sample_rate=int(payload.get("sampleRate") or 16000)
                    )
                    mime = "audio/wav"
                asr = await gemini_service.transcribe_and_translate_audio(
                    audio_bytes,
                    mime_type=mime,
                    source_lang=payload.get("sourceLang", src_lang),
                    target_lang=payload.get("targetLang", dst_lang),
                    japanese_options=ja_opts,
                    primary_pair=primary_pair,
                )
                await websocket.send_json({"type": "audio_translation", **asr})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Stateless WS closed with error: %s", exc)


@router.websocket("/ws/sessions/{session_id}")
async def session_realtime_ws(websocket: WebSocket, session_id: str) -> None:
    """
    Full Cicada Session Real-Time Pipeline over WebSocket:
      - `partial_text`: broadcasts low-latency `partial_subtitle` to all room viewers
      - `final_text`: context-aware JA<->EN translation + MongoDB persistence + `line_added` + auto notes
      - Binary PCM16/WAV frames or `audio_chunk` JSON: multimodal ASR + translation + persistence
      - `hold_to_talk`: simultaneous interpreting (`speaker="me"`) returning translated text + neural TTS audio
      - `apply_fix`: live ASR term fix with broadcast
      - `generate_notes`: triggers structured AI meeting notes refresh
      - `config`: updates session language/register settings live
    """
    db = get_db()
    session_repo = SessionRepository(db)
    glossary_repo = GlossaryRepository(db)
    session = await session_repo.get_session(session_id)
    if not session:
        await websocket.close(code=4404, reason="Session not found")
        return

    await ws_manager.connect(session_id, websocket)
    settings = get_settings()

    await websocket.send_json(
        {
            "type": "session_joined",
            "sessionId": session.id,
            "title": session.title,
            "sourceLang": session.sourceLang,
            "targetLang": session.targetLang,
            "primaryLangs": session.primaryLangs,
            "ttsVoice": session.ttsVoice,
            "ttsStyle": session.ttsStyle,
            "japaneseOptions": session.japaneseOptions.model_dump(mode="json"),
            "lineCount": len(session.lines),
            "subscribers": ws_manager.subscriber_count(session_id),
        }
    )

    async def _maybe_trigger_auto_notes() -> None:
        latest = await session_repo.get_session(session_id)
        if not latest:
            return
        covered = latest.notes.covered if latest.notes else 0
        if len(latest.lines) - covered >= settings.auto_notes_line_interval:
            lock = ws_manager.get_notes_lock(session_id)
            if not lock.locked():
                async with lock:
                    glossary = await glossary_repo.list_entries(session_id=session_id)
                    notes, voice_guesses = await gemini_service.generate_meeting_notes(
                        latest, final=False, glossary=glossary
                    )
                    saved = await session_repo.save_notes(
                        session_id, notes, voice_guesses=voice_guesses
                    )
                    if saved:
                        await ws_manager.broadcast(
                            session_id,
                            {
                                "type": "notes_updated",
                                "sessionId": session_id,
                                "notes": saved.model_dump(mode="json"),
                            },
                        )

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            session = await session_repo.get_session(session_id)
            if not session:
                await websocket.send_json({"type": "error", "detail": "Session deleted"})
                break

            primary_pair = (
                (session.primaryLangs[0], session.primaryLangs[1])
                if len(session.primaryLangs) >= 2
                else ("ja", "en")
            )

            # Raw binary PCM16/WAV stream chunk
            if msg.get("bytes"):
                wav_bytes = wrap_pcm16_as_wav(msg["bytes"], sample_rate=16000)
                glossary = await glossary_repo.list_entries(session_id=session_id)
                asr = await gemini_service.transcribe_and_translate_audio(
                    wav_bytes,
                    mime_type="audio/wav",
                    source_lang=session.sourceLang,
                    target_lang=session.targetLang,
                    japanese_options=session.japaneseOptions,
                    context_lines=session.lines[-6:],
                    glossary=glossary,
                    primary_pair=primary_pair,
                )
                if not asr.get("isSilence") and asr.get("transcript"):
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
                    line = await session_repo.append_line(
                        session_id,
                        src=asr["transcript"],
                        src_lang=asr.get("detectedSourceLang") or "en",
                        dst=asr.get("translatedText"),
                        dst_lang=asr.get("targetLang") or session.targetLang,
                        speaker="them",
                        via="system",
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
                        asyncio.create_task(_maybe_trigger_auto_notes())
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue
            payload = json.loads(raw_text)
            mtype = payload.get("type")

            if mtype == "ping":
                await websocket.send_json({"type": "pong"})

            elif mtype == "config":
                upd = SessionUpdateRequest(
                    sourceLang=payload.get("sourceLang"),
                    targetLang=payload.get("targetLang"),
                    ttsVoice=payload.get("ttsVoice") or payload.get("voice"),
                    ttsStyle=payload.get("ttsStyle") or payload.get("voiceStyle"),
                    japaneseOptions=(
                        JapaneseOptions.model_validate(payload["japaneseOptions"])
                        if payload.get("japaneseOptions")
                        else None
                    ),
                )
                updated = await session_repo.update_session(session_id, upd)
                if updated:
                    await ws_manager.broadcast(
                        session_id,
                        {
                            "type": "session_updated",
                            "sessionId": session_id,
                            "sourceLang": updated.sourceLang,
                            "targetLang": updated.targetLang,
                            "ttsVoice": updated.ttsVoice,
                            "ttsStyle": updated.ttsStyle,
                            "japaneseOptions": updated.japaneseOptions.model_dump(mode="json"),
                        },
                    )

            elif mtype == "partial_text":
                text_val = str(payload.get("text") or "").strip()
                if not text_val:
                    continue
                glossary = await glossary_repo.list_entries(session_id=session_id)
                partial_res = await gemini_service.translate_text(
                    text_val,
                    source_lang=payload.get("sourceLang") or session.sourceLang,
                    target_lang=payload.get("targetLang") or session.targetLang,
                    partial=True,
                    japanese_options=session.japaneseOptions,
                    glossary=glossary,
                    primary_pair=primary_pair,
                )
                await ws_manager.broadcast(
                    session_id,
                    {
                        "type": "partial_subtitle",
                        "sessionId": session_id,
                        "speaker": payload.get("speaker") or "them",
                        **partial_res.model_dump(mode="json", by_alias=True),
                    },
                )

            elif mtype == "final_text":
                text_val = str(payload.get("text") or "").strip()
                if not text_val:
                    continue
                glossary = await glossary_repo.list_entries(session_id=session_id)
                final_res = await gemini_service.translate_text(
                    text_val,
                    source_lang=payload.get("sourceLang") or session.sourceLang,
                    target_lang=payload.get("targetLang") or session.targetLang,
                    partial=False,
                    japanese_options=session.japaneseOptions,
                    context_lines=session.lines[-6:],
                    glossary=glossary,
                    primary_pair=primary_pair,
                )
                line = await session_repo.append_line(
                    session_id,
                    src=text_val,
                    src_lang=final_res.detectedSourceLang,
                    dst=final_res.translatedText,
                    dst_lang=final_res.targetLang,
                    speaker=payload.get("speaker") or "them",
                    via=payload.get("via") or "system",
                    voice=payload.get("voice"),
                    t=payload.get("t"),
                    fixes=final_res.fixes,
                    ja_meta=final_res.jaMeta,
                )
                if line:
                    await ws_manager.broadcast(
                        session_id,
                        {
                            "type": "line_added",
                            "sessionId": session_id,
                            "latencyMs": final_res.latencyMs,
                            "line": line.model_dump(mode="json", by_alias=True),
                        },
                    )
                    asyncio.create_task(_maybe_trigger_auto_notes())

            elif mtype == "hold_to_talk":
                # Cicada SpeakEngine mode: translate user speech/text & broadcast synthesized TTS
                text_val = str(payload.get("text") or "").strip()
                audio_b64 = payload.get("audioBase64")
                glossary = await glossary_repo.list_entries(session_id=session_id)

                if audio_b64 and not text_val:
                    raw_audio = base64.b64decode(audio_b64)
                    mime = payload.get("mimeType") or "audio/wav"
                    if mime in ("audio/pcm", "audio/raw", "application/octet-stream"):
                        raw_audio = wrap_pcm16_as_wav(
                            raw_audio, sample_rate=int(payload.get("sampleRate") or 16000)
                        )
                        mime = "audio/wav"
                    asr = await gemini_service.transcribe_and_translate_audio(
                        raw_audio,
                        mime_type=mime,
                        source_lang=payload.get("sourceLang") or session.sourceLang,
                        target_lang=payload.get("targetLang") or session.targetLang,
                        japanese_options=session.japaneseOptions,
                        context_lines=session.lines[-6:],
                        glossary=glossary,
                        primary_pair=primary_pair,
                    )
                    if asr.get("isSilence") or not asr.get("translatedText"):
                        await websocket.send_json({"type": "hold_to_talk_skipped", "reason": "silence"})
                        continue
                    src_txt = asr["transcript"]
                    src_l = asr.get("detectedSourceLang") or "en"
                    dst_txt = asr["translatedText"]
                    dst_l = asr.get("targetLang") or session.targetLang
                    fixes = []
                    ja_meta = (
                        JapaneseMetadata.model_validate(asr["jaMeta"])
                        if asr.get("jaMeta")
                        else None
                    )
                else:
                    if not text_val:
                        continue
                    trans = await gemini_service.translate_text(
                        text_val,
                        source_lang=payload.get("sourceLang") or session.sourceLang,
                        target_lang=payload.get("targetLang") or session.targetLang,
                        partial=False,
                        japanese_options=session.japaneseOptions,
                        context_lines=session.lines[-6:],
                        glossary=glossary,
                        primary_pair=primary_pair,
                    )
                    src_txt = text_val
                    src_l = trans.detectedSourceLang
                    dst_txt = trans.translatedText
                    dst_l = trans.targetLang
                    fixes = trans.fixes
                    ja_meta = trans.jaMeta

                line = await session_repo.append_line(
                    session_id,
                    src=src_txt,
                    src_lang=src_l,
                    dst=dst_txt,
                    dst_lang=dst_l,
                    speaker="me",
                    via="mic",
                    fixes=fixes,
                    ja_meta=ja_meta,
                )
                tts = await speech_service.synthesize_speech(
                    dst_txt,
                    lang_code=dst_l,
                    voice=payload.get("voice") or session.ttsVoice,
                    gender=payload.get("voiceGender") or "female",
                    style=payload.get("voiceStyle") or session.ttsStyle,
                    register_style=session.japaneseOptions.register_style,
                    high_quality=bool(payload.get("highQualityTts", False)),
                )
                await ws_manager.broadcast(
                    session_id,
                    {
                        "type": "interpreted_speech",
                        "sessionId": session_id,
                        "line": line.model_dump(mode="json", by_alias=True) if line else None,
                        "tts": tts,
                    },
                )

            elif mtype == "audio_chunk":
                b64_data = payload.get("audioBase64") or ""
                if not b64_data:
                    continue
                audio_bytes = base64.b64decode(b64_data)
                mime = payload.get("mimeType") or "audio/wav"
                if mime in ("audio/pcm", "audio/raw", "application/octet-stream"):
                    audio_bytes = wrap_pcm16_as_wav(
                        audio_bytes, sample_rate=int(payload.get("sampleRate") or 16000)
                    )
                    mime = "audio/wav"
                glossary = await glossary_repo.list_entries(session_id=session_id)
                asr = await gemini_service.transcribe_and_translate_audio(
                    audio_bytes,
                    mime_type=mime,
                    source_lang=payload.get("sourceLang") or session.sourceLang,
                    target_lang=payload.get("targetLang") or session.targetLang,
                    japanese_options=session.japaneseOptions,
                    context_lines=session.lines[-6:],
                    glossary=glossary,
                    primary_pair=primary_pair,
                )
                if not asr.get("isSilence") and asr.get("transcript"):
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
                    line = await session_repo.append_line(
                        session_id,
                        src=asr["transcript"],
                        src_lang=asr.get("detectedSourceLang") or "en",
                        dst=asr.get("translatedText"),
                        dst_lang=asr.get("targetLang") or session.targetLang,
                        speaker=payload.get("speaker") or "them",
                        via="system",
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
                        asyncio.create_task(_maybe_trigger_auto_notes())

            elif mtype == "apply_fix":
                modified = await session_repo.apply_fix_and_snapshot(
                    session_id,
                    line_id=payload.get("lineId"),
                    from_text=str(payload.get("from") or ""),
                    to_text=str(payload.get("to") or ""),
                    action=str(payload.get("action") or "apply"),
                    apply_all=bool(payload.get("applyAll", False)),
                )
                await ws_manager.broadcast(
                    session_id,
                    {
                        "type": "fixes_applied",
                        "sessionId": session_id,
                        "modifiedCount": len(modified),
                        "lines": [l.model_dump(mode="json", by_alias=True) for l in modified],
                    },
                )

            elif mtype == "generate_notes":
                glossary = await glossary_repo.list_entries(session_id=session_id)
                notes, voice_guesses = await gemini_service.generate_meeting_notes(
                    session,
                    notes_lang=payload.get("language"),
                    final=bool(payload.get("final", False)),
                    glossary=glossary,
                )
                saved = await session_repo.save_notes(
                    session_id, notes, voice_guesses=voice_guesses
                )
                if saved:
                    await ws_manager.broadcast(
                        session_id,
                        {
                            "type": "notes_updated",
                            "sessionId": session_id,
                            "notes": saved.model_dump(mode="json"),
                        },
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Session WS %s closed with error: %s", session_id, exc)
    finally:
        ws_manager.disconnect(session_id, websocket)
