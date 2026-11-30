from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from fastapi import WebSocket

from app.core.japanese import normalize_lang_code
from app.models.meeting_schemas import ParticipantPresence
from app.models.schemas import JapaneseMetadata, JapaneseOptions, TranscriptLine, utc_now
from app.services.gemini_service import gemini_service
from app.services.speech_service import speech_service

logger = logging.getLogger(__name__)


@dataclass
class ConnectedParticipant:
    websocket: WebSocket
    presence: ParticipantPresence


class MeetingHub:
    """
    Real-time multi-participant Zoom-like AI Meeting Hub:
    - Tracks live participant roster & per-person language preferences (`speakingLang` & `listeningLang`)
    - Relays peer-to-peer WebRTC signaling (`webrtc_offer`, `webrtc_answer`, `webrtc_ice`) for camera & screen share
    - Performs parallel per-language Gemini translation + neural TTS synthesis so every participant
      hears & reads the meeting in their own chosen language!
    """

    def __init__(self) -> None:
        # room_code -> { participant_id -> ConnectedParticipant }
        self._rooms: Dict[str, Dict[str, ConnectedParticipant]] = {}

    def list_participants(self, room_code: str) -> List[ParticipantPresence]:
        room = self._rooms.get(room_code.lower(), {})
        return [cp.presence for cp in room.values()]

    def total_live_stats(self) -> Dict[str, int]:
        active_rooms = sum(1 for r in self._rooms.values() if len(r) > 0)
        live_participants = sum(len(r) for r in self._rooms.values())
        return {
            "activeLiveRooms": active_rooms,
            "liveParticipants": live_participants,
        }

    async def join(
        self,
        room_code: str,
        websocket: WebSocket,
        presence: ParticipantPresence,
    ) -> List[ParticipantPresence]:
        code = room_code.lower()
        await websocket.accept()
        if code not in self._rooms:
            self._rooms[code] = {}
        self._rooms[code][presence.participantId] = ConnectedParticipant(
            websocket=websocket,
            presence=presence,
        )
        await self.broadcast(
            code,
            {
                "type": "participant_joined",
                "participant": presence.model_dump(mode="json"),
                "participants": [p.model_dump(mode="json") for p in self.list_participants(code)],
            },
            exclude_id=presence.participantId,
        )
        return self.list_participants(code)

    async def leave(
        self,
        room_code: str,
        participant_id: str,
        websocket: Optional[WebSocket] = None,
    ) -> None:
        code = room_code.lower()
        room = self._rooms.get(code)
        if not room or participant_id not in room:
            return
        # Only remove if this exact WebSocket is still the active one for `participant_id`
        if websocket is not None and room[participant_id].websocket is not websocket:
            return
        room.pop(participant_id, None)
        if not room:
            self._rooms.pop(code, None)
            return
        await self.broadcast(
            code,
            {
                "type": "participant_left",
                "participantId": participant_id,
                "participants": [p.model_dump(mode="json") for p in self.list_participants(code)],
            },
        )

    async def update_participant(
        self,
        room_code: str,
        participant_id: str,
        patch: Dict[str, Any],
    ) -> Optional[ParticipantPresence]:
        code = room_code.lower()
        room = self._rooms.get(code)
        if not room or participant_id not in room:
            return None
        current = room[participant_id].presence
        data = current.model_dump()
        has_unified = bool(patch.get("language"))
        if has_unified:
            norm_l = normalize_lang_code(str(patch["language"]), default="en")
            data["language"] = norm_l
            data["speakingLang"] = norm_l
            data["listeningLang"] = norm_l

        for key in (
            "displayName",
            "ttsVoice",
            "registerStyle",
            "autoTts",
            "micMuted",
            "camEnabled",
            "screenSharing",
            "isSpeaking",
        ):
            if key in patch and patch[key] is not None:
                data[key] = patch[key]

        if not has_unified:
            for k in ("speakingLang", "listeningLang"):
                if k in patch and patch[k] is not None:
                    data[k] = normalize_lang_code(str(patch[k]), default="en")
            data["language"] = data.get("listeningLang") or data.get("language") or "en"
        updated = ParticipantPresence.model_validate(data)
        room[participant_id].presence = updated

        await self.broadcast(
            code,
            {
                "type": "participant_updated",
                "participant": updated.model_dump(mode="json"),
                "participants": [p.model_dump(mode="json") for p in self.list_participants(code)],
            },
        )
        return updated

    async def send_to_participant(
        self,
        room_code: str,
        target_participant_id: str,
        event: Dict[str, Any],
    ) -> bool:
        code = room_code.lower()
        room = self._rooms.get(code)
        if not room or target_participant_id not in room:
            return False
        target = room[target_participant_id]
        try:
            await target.websocket.send_json(event)
            return True
        except Exception:
            await self.leave(code, target_participant_id)
            return False

    async def broadcast(
        self,
        room_code: str,
        event: Dict[str, Any],
        *,
        exclude_id: Optional[str] = None,
    ) -> None:
        code = room_code.lower()
        room = self._rooms.get(code)
        if not room:
            return
        stale: List[str] = []
        for pid, cp in list(room.items()):
            if exclude_id and pid == exclude_id:
                continue
            try:
                await cp.websocket.send_json(event)
            except Exception:
                stale.append(pid)
        for pid in stale:
            await self.leave(code, pid)

    async def fanout_utterance(
        self,
        *,
        room_code: str,
        speaker: ParticipantPresence,
        original_text: str,
        detected_lang: str,
        context_lines: List[TranscriptLine],
        initial_ja_meta: Optional[JapaneseMetadata] = None,
    ) -> Dict[str, Any]:
        """
        Translates `original_text` once per unique `(listeningLang, registerStyle)` needed in the room,
        synthesizes neural TTS per unique `(listeningLang, ttsVoice, registerStyle)` for listeners with `autoTts`,
        and delivers each participant's personalized payload simultaneously!
        """
        code = room_code.lower()
        room = self._rooms.get(code, {})
        utterance_id = f"utt_{uuid.uuid4().hex[:10]}"
        norm_src = normalize_lang_code(detected_lang, default="en")
        now_iso = utc_now().isoformat()

        # Collect unique translation targets across all connected participants
        translation_keys: set[Tuple[str, str]] = set()
        tts_keys: set[Tuple[str, str, str]] = set()

        for pid, cp in room.items():
            target_l = normalize_lang_code(cp.presence.listeningLang, default="ja")
            reg = cp.presence.registerStyle or "polite"
            if target_l != norm_src:
                translation_keys.add((target_l, reg))
            # Synthesize TTS only for OTHER participants who have autoTts enabled
            if pid != speaker.participantId and cp.presence.autoTts:
                voice_id = cp.presence.ttsVoice or "Kore"
                tts_keys.add((target_l, voice_id, reg))

        # Always ensure we also translate into the opposite of EN<->JA if nobody else is in the room yet
        # so a solo host testing the room immediately sees live bilingual subtitles in their chosen listeningLang!
        host_target = normalize_lang_code(speaker.listeningLang, default="ja")
        if host_target != norm_src:
            translation_keys.add((host_target, speaker.registerStyle or "polite"))

        translations_map: Dict[Tuple[str, str], Tuple[str, Optional[JapaneseMetadata]]] = {}

        async def _run_translation(dst_lang: str, reg_style: str) -> None:
            opts = JapaneseOptions(
                register_style=reg_style,  # type: ignore[arg-type]
                include_romaji=True,
                include_furigana=True,
                auto_bidirectional_ja_en=False,  # Explicit listener target language!
            )
            res = await gemini_service.translate_text(
                original_text,
                source_lang=norm_src,
                target_lang=dst_lang,
                partial=False,
                japanese_options=opts,
                context_lines=context_lines[-6:],
                primary_pair=(norm_src, dst_lang),
            )
            translations_map[(dst_lang, reg_style)] = (res.translatedText, res.jaMeta)

        if translation_keys:
            await asyncio.gather(
                *(_run_translation(dl, rg) for dl, rg in translation_keys),
                return_exceptions=True,
            )

        tts_map: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

        async def _run_tts(dst_lang: str, voice_id: str, reg_style: str) -> None:
            text_to_speak = (
                original_text
                if dst_lang == norm_src
                else translations_map.get((dst_lang, reg_style), ("", None))[0]
            )
            if not text_to_speak:
                return
            tts_payload = await speech_service.synthesize_speech(
                text_to_speak,
                lang_code=dst_lang,
                voice=voice_id,
                register_style=reg_style,
            )
            tts_map[(dst_lang, voice_id, reg_style)] = tts_payload

        if tts_keys:
            await asyncio.gather(
                *(_run_tts(dl, vc, rg) for dl, vc, rg in tts_keys),
                return_exceptions=True,
            )

        # Deliver personalized event to every participant in the room
        flat_translations: Dict[str, str] = {norm_src: original_text}
        chosen_ja_meta = initial_ja_meta
        for (dl, _rg), (txt, jm) in translations_map.items():
            if txt:
                flat_translations[dl] = txt
            if jm and not chosen_ja_meta:
                chosen_ja_meta = jm

        stale: List[str] = []
        for pid, cp in list(room.items()):
            p = cp.presence
            target_l = normalize_lang_code(p.listeningLang, default="ja")
            reg = p.registerStyle or "polite"
            if target_l == norm_src:
                heard_text = original_text
                jm_out = initial_ja_meta
            else:
                heard_text, jm_out = translations_map.get(
                    (target_l, reg), (original_text, initial_ja_meta)
                )

            tts_out = None
            if pid != speaker.participantId and p.autoTts:
                tts_out = tts_map.get((target_l, p.ttsVoice or "Kore", reg))

            personal_event = {
                "type": "meeting_utterance",
                "id": utterance_id,
                "roomCode": code,
                "speakerId": speaker.participantId,
                "speakerName": speaker.displayName,
                "speakingLang": speaker.speakingLang,
                "originalText": original_text,
                "detectedLang": norm_src,
                "translatedText": heard_text,
                "targetLang": target_l,
                "jaMeta": jm_out.model_dump(mode="json") if jm_out else None,
                "tts": tts_out,
                "createdAt": now_iso,
            }
            try:
                await cp.websocket.send_json(personal_event)
            except Exception:
                stale.append(pid)

        for pid in stale:
            await self.leave(code, pid)

        return {
            "id": utterance_id,
            "roomCode": code,
            "speakerId": speaker.participantId,
            "speakerName": speaker.displayName,
            "originalText": original_text,
            "detectedLang": norm_src,
            "translations": flat_translations,
            "jaMeta": chosen_ja_meta.model_dump(mode="json") if chosen_ja_meta else None,
            "createdAt": now_iso,
        }


meeting_hub = MeetingHub()
