from __future__ import annotations

import base64
import json
import logging
import uuid
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.database import get_db
from app.core.japanese import detect_script_language, normalize_lang_code
from app.core.security import get_optional_current_user
from app.models.meeting_schemas import (
    MeetingCreateRequest,
    MeetingRoomRecord,
    ParticipantPresence,
)
from app.models.schemas import JapaneseMetadata, JapaneseOptions
from app.repositories.meeting_repo import MeetingRepository
from app.repositories.session_repo import SessionRepository
from app.services.gemini_service import gemini_service
from app.services.meeting_hub import meeting_hub
from app.services.speech_service import wrap_pcm16_as_wav

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Live Multilingual Meetings (Zoom-Style)"])


def _enrich_live_participants(room: MeetingRoomRecord) -> MeetingRoomRecord:
    room.activeParticipants = meeting_hub.list_participants(room.roomCode)
    return room


@router.post("/api/v1/meetings", response_model=MeetingRoomRecord, status_code=status.HTTP_201_CREATED)
async def create_meeting_room(
    req: MeetingCreateRequest,
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
) -> MeetingRoomRecord:
    repo = MeetingRepository(db)
    host_uid = current_user["id"] if current_user else None
    host_name = (
        req.hostName
        or (current_user["username"] if current_user else None)
        or "Host"
    )
    room = await repo.create_room(req, host_user_id=host_uid, host_name=host_name)
    return _enrich_live_participants(room)


@router.get("/api/v1/meetings")
async def list_meeting_rooms(
    limit: int = Query(default=25, ge=1, le=100),
    db: AsyncIOMotorDatabase = Depends(get_db),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    repo = MeetingRepository(db)
    uid = current_user["id"] if current_user else None
    rooms = await repo.list_rooms(user_id=uid, limit=limit)
    enriched = [_enrich_live_participants(r) for r in rooms]
    return {"count": len(enriched), "meetings": enriched}


@router.get("/api/v1/meetings/{room_code}")
async def get_meeting_room(
    room_code: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = MeetingRepository(db)
    room = await repo.get_by_code(room_code)
    if not room:
        raise HTTPException(status_code=404, detail="Meeting room not found. Check the meeting code or link.")
    recent = await repo.get_recent_utterances(room_code, limit=60)
    enriched = _enrich_live_participants(room)
    return {
        **enriched.model_dump(mode="json"),
        "recentUtterances": recent,
    }


@router.post("/api/v1/meetings/{room_code}/end")
async def end_meeting_room(
    room_code: str,
    db: AsyncIOMotorDatabase = Depends(get_db),
) -> Dict[str, Any]:
    repo = MeetingRepository(db)
    room = await repo.end_room(room_code)
    if not room:
        raise HTTPException(status_code=404, detail="Meeting room not found.")
    await meeting_hub.broadcast(
        room_code,
        {"type": "meeting_ended", "roomCode": room.roomCode},
    )
    return {"ended": True, "roomCode": room.roomCode, "sessionId": room.sessionId}


@router.websocket("/ws/meetings/{room_code}")
async def meeting_room_ws(
    websocket: WebSocket,
    room_code: str,
    participantId: Optional[str] = Query(default=None),
    name: str = Query(default="Guest"),
    language: Optional[str] = Query(default=None, description="Single unified user language"),
    speakingLang: Optional[str] = Query(default=None),
    listeningLang: Optional[str] = Query(default=None),
    ttsVoice: str = Query(default="Kore"),
    registerStyle: str = Query(default="polite"),
    autoTts: bool = Query(default=True),
) -> None:
    """
    Full-Duplex Multi-Participant Meeting Room WebSocket:
      - Presence & live participant roster (`participant_joined`, `participant_left`, `participant_updated`)
      - Peer-to-peer WebRTC signaling (`webrtc_offer`, `webrtc_answer`, `webrtc_ice`) for camera & screen share
      - Live speaking indicator (`speaking_state`)
      - Spoken audio (`speech_audio`) or text (`speech_text`) -> transcribed once & translated/spoken
        in parallel into EVERY participant's individual `listeningLang`!
    """
    db = get_db()
    meeting_repo = MeetingRepository(db)
    session_repo = SessionRepository(db)

    room = await meeting_repo.get_by_code(room_code)
    if not room:
        await websocket.close(code=4404, reason="Meeting room not found")
        return

    pid = (participantId or "").strip() or f"p_{uuid.uuid4().hex[:10]}"
    reg = registerStyle if registerStyle in ("polite", "keigo", "casual", "literal", "natural") else "polite"

    # Single unified language per participant (falls back to explicit speakingLang/listeningLang if provided)
    unified_lang = normalize_lang_code(language or listeningLang or speakingLang or "en", default="en")
    eff_speak = normalize_lang_code(speakingLang or language or unified_lang, default=unified_lang)
    eff_listen = normalize_lang_code(listeningLang or language or unified_lang, default=unified_lang)

    presence = ParticipantPresence(
        participantId=pid,
        displayName=(name or "Guest").strip()[:60] or "Guest",
        language=unified_lang,
        speakingLang=eff_speak,
        listeningLang=eff_listen,
        ttsVoice=(ttsVoice or "Kore").strip(),
        registerStyle=reg,  # type: ignore[arg-type]
        autoTts=autoTts,
    )

    try:
        participants = await meeting_hub.join(room.roomCode, websocket, presence)
        recent_utterances = await meeting_repo.get_recent_utterances(room.roomCode, limit=50)

        await websocket.send_json(
            {
                "type": "room_joined",
                "roomCode": room.roomCode,
                "sessionId": room.sessionId,
                "title": room.title,
                "participantId": pid,
                "me": presence.model_dump(mode="json"),
                "participants": [p.model_dump(mode="json") for p in participants],
                "recentUtterances": recent_utterances,
            }
        )

        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            raw_text = msg.get("text")
            if not raw_text:
                continue

            payload: Dict[str, Any] = json.loads(raw_text)
            mtype = payload.get("type")

            if mtype == "ping":
                await websocket.send_json({"type": "pong"})

            elif mtype == "update_preferences":
                updated = await meeting_hub.update_participant(room.roomCode, pid, payload)
                if updated:
                    presence = updated

            elif mtype == "speaking_state":
                is_speaking = bool(payload.get("isSpeaking", False))
                presence.isSpeaking = is_speaking
                await meeting_hub.broadcast(
                    room.roomCode,
                    {
                        "type": "speaking_state",
                        "participantId": pid,
                        "isSpeaking": is_speaking,
                        "level": float(payload.get("level") or 0.0),
                    },
                    exclude_id=pid,
                )

            elif mtype in ("webrtc_offer", "webrtc_answer", "webrtc_ice"):
                target_id = str(payload.get("targetId") or "")
                if target_id:
                    await meeting_hub.send_to_participant(
                        room.roomCode,
                        target_id,
                        {
                            "type": mtype,
                            "fromId": pid,
                            "fromName": presence.displayName,
                            "sdp": payload.get("sdp"),
                            "candidate": payload.get("candidate"),
                        },
                    )

            elif mtype == "partial_speech":
                # Ultra-fast interim caption preview broadcast to room
                txt = str(payload.get("text") or "").strip()
                if txt:
                    await meeting_hub.broadcast(
                        room.roomCode,
                        {
                            "type": "partial_caption",
                            "speakerId": pid,
                            "speakerName": presence.displayName,
                            "speakingLang": presence.speakingLang,
                            "text": txt,
                        },
                    )

            elif mtype == "speech_text":
                txt = str(payload.get("text") or "").strip()
                if not txt:
                    continue
                src_hint = presence.speakingLang
                det_lang = (
                    detect_script_language(txt)
                    if src_hint == "auto"
                    else normalize_lang_code(src_hint, default="en")
                )
                session = await session_repo.get_session(room.sessionId)
                ctx_lines = session.lines[-6:] if session else []

                utt_doc = await meeting_hub.fanout_utterance(
                    room_code=room.roomCode,
                    speaker=presence,
                    original_text=txt,
                    detected_lang=det_lang,
                    context_lines=ctx_lines,
                )
                await meeting_repo.append_utterance(room.roomCode, utt_doc)

                # Also append to backing SessionRecord so AI Meeting Notes & SRT/Markdown exports work!
                default_dst = normalize_lang_code(presence.listeningLang, default="ja")
                dst_txt = utt_doc["translations"].get(default_dst)
                await session_repo.append_line(
                    room.sessionId,
                    src=txt,
                    src_lang=det_lang,
                    dst=dst_txt if default_dst != det_lang else None,
                    dst_lang=default_dst,
                    speaker=presence.displayName,
                    via="room",
                )

            elif mtype == "speech_audio":
                b64_audio = str(payload.get("audioBase64") or "")
                if not b64_audio:
                    continue
                audio_bytes = base64.b64decode(b64_audio)
                mime = str(payload.get("mimeType") or "audio/wav")
                if mime in ("audio/pcm", "audio/raw", "application/octet-stream"):
                    audio_bytes = wrap_pcm16_as_wav(
                        audio_bytes,
                        sample_rate=int(payload.get("sampleRate") or 16000),
                    )
                    mime = "audio/wav"

                session = await session_repo.get_session(room.sessionId)
                ctx_lines = session.lines[-6:] if session else []

                # Transcribe speech once in speaker's language
                asr = await gemini_service.transcribe_and_translate_audio(
                    audio_bytes,
                    mime_type=mime,
                    source_lang=presence.speakingLang,
                    target_lang=presence.listeningLang,
                    japanese_options=JapaneseOptions(register_style=presence.registerStyle),
                    context_lines=ctx_lines,
                )
                transcript = str(asr.get("transcript") or "").strip()
                if asr.get("isSilence") or not transcript:
                    continue

                det_lang = normalize_lang_code(
                    str(asr.get("detectedSourceLang") or presence.speakingLang),
                    default="en",
                )
                init_ja = (
                    JapaneseMetadata.model_validate(asr["jaMeta"])
                    if asr.get("jaMeta")
                    else None
                )

                utt_doc = await meeting_hub.fanout_utterance(
                    room_code=room.roomCode,
                    speaker=presence,
                    original_text=transcript,
                    detected_lang=det_lang,
                    context_lines=ctx_lines,
                    initial_ja_meta=init_ja,
                )
                await meeting_repo.append_utterance(room.roomCode, utt_doc)

                default_dst = normalize_lang_code(presence.listeningLang, default="ja")
                dst_txt = utt_doc["translations"].get(default_dst)
                await session_repo.append_line(
                    room.sessionId,
                    src=transcript,
                    src_lang=det_lang,
                    dst=dst_txt if default_dst != det_lang else None,
                    dst_lang=default_dst,
                    speaker=presence.displayName,
                    via="room",
                    ja_meta=init_ja,
                )

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        if "ClientDisconnected" not in type(exc).__name__ and "WebSocketDisconnect" not in type(exc).__name__:
            logger.warning("Meeting WS %s (%s) closed with error: %s", room_code, pid, exc)
    finally:
        await meeting_hub.leave(room.roomCode, pid, websocket)
