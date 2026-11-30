from __future__ import annotations

import base64
import io
import logging
import struct
import time
import wave
from typing import Any, Dict, List, Optional, Tuple

import httpx
from google import genai

from app.core.config import FEATURED_GEMINI_VOICES, LANGUAGE_MAP, get_settings
from app.core.japanese import normalize_lang_code

logger = logging.getLogger(__name__)

_GEMINI_REST_BASE = "https://generativelanguage.googleapis.com/v1beta"
_INTERACTIONS_API_REVISION = "2026-05-20"

_DEFAULT_PREVIEW_TEXTS: Dict[str, str] = {
    "ja": "こんにちは。リアルタイム通訳の音声プレビューです。本日の会議もよろしくお願いいたします。",
    "en": "Hello! This is a live voice preview for simultaneous interpretation. Let's get started.",
    "zh": "您好，这是实时同声传译的语音预览。",
    "ko": "안녕하세요. 실시간 통역 음성 미리듣기입니다.",
    "es": "Hola, esta es una vista previa de voz para interpretación simultánea.",
    "fr": "Bonjour, voici un aperçu vocal pour l'interprétation simultanée.",
    "de": "Hallo, dies ist eine Sprachvorschau für die Simultandolmetschung.",
}

# Distinct per-persona neural fallback mapping (used ONLY if Gemini TTS is unreachable/rate-limited)
# Uses Microsoft MultilingualNeural & native JA/EN voices so every persona sounds genuinely distinct.
_DISTINCT_EDGE_VOICE_MAP: Dict[str, Tuple[str, str, str]] = {
    # voice_id_lower: (multilingual_or_en_voice, ja_specific_voice, rate_adjust)
    "kore": ("en-US-AvaMultilingualNeural", "ja-JP-NanamiNeural", "+0%"),
    "puck": ("en-US-AndrewMultilingualNeural", "ja-JP-KeitaNeural", "+4%"),
    "aoede": ("en-US-EmmaMultilingualNeural", "en-US-EmmaMultilingualNeural", "+2%"),
    "charon": ("en-US-BrianMultilingualNeural", "en-US-BrianMultilingualNeural", "-4%"),
    "zephyr": ("fr-FR-VivienneMultilingualNeural", "fr-FR-VivienneMultilingualNeural", "+3%"),
    "fenrir": ("en-AU-WilliamMultilingualNeural", "en-AU-WilliamMultilingualNeural", "+5%"),
    "leda": ("pt-BR-ThalitaMultilingualNeural", "pt-BR-ThalitaMultilingualNeural", "+0%"),
    "orus": ("fr-FR-RemyMultilingualNeural", "fr-FR-RemyMultilingualNeural", "-3%"),
    "ja-jp-advisor-2": ("en-US-AvaMultilingualNeural", "ja-JP-NanamiNeural", "-3%"),
    "ja-jp-advisor-1": ("en-US-BrianMultilingualNeural", "ja-JP-KeitaNeural", "-4%"),
    "en-us-advisor-1": ("en-US-AriaNeural", "en-US-AvaMultilingualNeural", "-2%"),
    "achird": ("it-IT-GiuseppeMultilingualNeural", "ko-KR-HyunsuMultilingualNeural", "+2%"),
}


def wrap_pcm16_as_wav(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wraps raw 16-bit little-endian PCM frames into a valid RIFF WAV buffer for Gemini ASR."""
    if pcm_bytes[:4] == b"RIFF":
        return pcm_bytes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def _generate_tone_fallback_wav(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    num_samples = int(duration_sec * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = struct.pack("<" + "h" * num_samples, *([0] * num_samples))
        wf.writeframes(frames)
    return buf.getvalue()


def _lang_to_bcp47(lang_code: str) -> str:
    norm = normalize_lang_code(lang_code, default="ja")
    entry = LANGUAGE_MAP.get(norm.lower())
    if entry and entry.get("bcp47"):
        return str(entry["bcp47"])
    if "-" in lang_code:
        return lang_code
    return "ja-JP" if norm == "ja" else "en-US"


def _default_style_for_register(register_style: Optional[str]) -> str:
    mapping = {
        "keigo": "respectful, poised executive business tone",
        "polite": "polite, clear, and natural conversational tone",
        "casual": "warm, relaxed, and friendly conversational tone",
        "literal": "clear, neutral, and steady delivery",
        "natural": "natural, expressive, and clear",
    }
    return mapping.get(register_style or "polite", "polite, clear, and natural")


def _extract_audio_from_rest_interaction(data: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """Extracts `(base64_audio, mime_type)` from raw REST `/v1beta/interactions` `steps` JSON."""
    steps = data.get("steps") or []
    found_b64: Optional[str] = None
    found_mime: str = "audio/wav"
    for step in steps:
        if step.get("type") == "model_output":
            for part in step.get("content") or []:
                if part.get("type") == "audio" and part.get("data"):
                    found_b64 = str(part["data"])
                    found_mime = str(part.get("mime_type") or part.get("mimeType") or "audio/wav")
    return (found_b64, found_mime) if found_b64 else None


class SpeechService:
    """
    Gemini Native Multi-Voice Speech Engine (`gemini-3.8-flash-lite-tts` & `gemini-3.8-flash-tts`):
    - Works seamlessly with BOTH `google-genai >= 3.x` AND older Python environments (`1.x`)
      by falling back directly to the official Gemini `v1beta` REST endpoints via `httpx`!
    - Supports all Gemini prebuilt voices (`Kore`, `Puck`, `Aoede`, `Charon`, `Zephyr`, `Fenrir`,
      `Leda`, `Orus`, native `ja-jp-*` / `en-us-*` Extended Voice Library voices, and custom `voice_...`).
    """

    def __init__(self) -> None:
        self._v1beta_client: Optional[genai.Client] = None
        self._http_client: Optional[httpx.AsyncClient] = None
        self._sdk_interactions_supported: Optional[bool] = None

    @property
    def client(self) -> genai.Client:
        if self._v1beta_client is None:
            settings = get_settings()
            self._v1beta_client = genai.Client(
                vertexai=settings.use_vertexai_express,
                api_key=settings.gemini_api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._v1beta_client

    @property
    def http(self) -> httpx.AsyncClient:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.AsyncClient(timeout=35.0)
        return self._http_client

    def _rest_headers(self, include_revision: bool = True) -> Dict[str, str]:
        headers = {
            "x-goog-api-key": get_settings().gemini_api_key,
            "Content-Type": "application/json",
        }
        if include_revision:
            headers["api-revision"] = _INTERACTIONS_API_REVISION
        return headers

    def select_voice(
        self,
        lang_code: str,
        *,
        voice: Optional[str] = None,
        gender: str = "female",
    ) -> str:
        if voice and voice.strip():
            return voice.strip()
        norm = normalize_lang_code(lang_code, default="ja")
        entry = LANGUAGE_MAP.get(norm.lower(), LANGUAGE_MAP["ja"])
        if gender == "male":
            return str(entry.get("defaultVoiceMale") or "Puck")
        return str(entry.get("defaultVoiceFemale") or get_settings().default_tts_voice or "Kore")

    async def _synthesize_via_rest(
        self,
        *,
        tts_model: str,
        content_block: Dict[str, Any],
        chosen_voice: str,
    ) -> Optional[Tuple[str, str]]:
        """Direct official Gemini `/v1beta/interactions` REST call (immune to older SDK versions)."""
        payload = {
            "model": tts_model,
            "input": [{"type": "user_input", "content": [content_block]}],
            "response_format": {"type": "audio"},
            "generation_config": {
                "speech_config": [{"voice": chosen_voice}],
            },
            "store": False,
        }
        resp = await self.http.post(
            f"{_GEMINI_REST_BASE}/interactions",
            headers=self._rest_headers(include_revision=True),
            json=payload,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        return _extract_audio_from_rest_interaction(resp.json())

    async def synthesize_speech(
        self,
        text: str,
        lang_code: str = "ja",
        *,
        voice: Optional[str] = None,
        gender: str = "female",
        style: Optional[str] = None,
        register_style: Optional[str] = None,
        high_quality: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        settings = get_settings()
        chosen_voice = self.select_voice(lang_code, voice=voice, gender=gender)
        effective_style = (style or "").strip() or _default_style_for_register(register_style)

        primary_model = (
            settings.gemini_tts_hq_model if high_quality else settings.gemini_tts_model
        )
        fallback_model = (
            settings.gemini_tts_model if high_quality else settings.gemini_tts_hq_model
        )
        candidate_models = [primary_model]
        if fallback_model not in candidate_models:
            candidate_models.append(fallback_model)

        content_block: Dict[str, Any] = {"type": "text", "text": text}
        if effective_style:
            content_block["annotations"] = [
                {"type": "speech_metadata", "style": effective_style}
            ]

        for tts_model in candidate_models:
            # 1. Try modern `google-genai >= 2.0` SDK if supported
            if self._sdk_interactions_supported is not False:
                try:
                    interaction = await self.client.aio.interactions.create(
                        model=tts_model,
                        input=[{"type": "user_input", "content": [content_block]}],
                        response_format={"type": "audio"},
                        generation_config={
                            "speech_config": [{"voice": chosen_voice}],
                        },
                        store=False,
                    )
                    out_audio = getattr(interaction, "output_audio", None)
                    if out_audio and getattr(out_audio, "data", None):
                        self._sdk_interactions_supported = True
                        b64_str = out_audio.data
                        raw_len = (len(b64_str) * 3) // 4
                        return {
                            "voice": chosen_voice,
                            "style": effective_style,
                            "model": tts_model,
                            "mimeType": getattr(out_audio, "mime_type", None) or "audio/wav",
                            "audioBase64": b64_str,
                            "byteLength": raw_len,
                            "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
                            "provider": "gemini-tts",
                        }
                except Exception as sdk_exc:
                    if "legacy Interactions API schema" in str(sdk_exc):
                        # Cache so future requests go straight to fast httpx REST without SDK warning
                        self._sdk_interactions_supported = False
                    else:
                        logger.debug("SDK interactions TTS attempt note: %s", str(sdk_exc)[:140])

            # 2. Direct Gemini v1beta REST API (`api-revision: 2026-05-20`) — works in ANY Python env!
            try:
                rest_audio = await self._synthesize_via_rest(
                    tts_model=tts_model,
                    content_block=content_block,
                    chosen_voice=chosen_voice,
                )
                if rest_audio:
                    b64_str, mime_type = rest_audio
                    raw_len = (len(b64_str) * 3) // 4
                    return {
                        "voice": chosen_voice,
                        "style": effective_style,
                        "model": tts_model,
                        "mimeType": mime_type,
                        "audioBase64": b64_str,
                        "byteLength": raw_len,
                        "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
                        "provider": "gemini-tts",
                    }
            except Exception as rest_exc:
                logger.warning(
                    "Gemini TTS REST %s failed for voice '%s' (%s); trying next.",
                    tts_model,
                    chosen_voice,
                    str(rest_exc)[:160],
                )

        # 3. Distinct multi-persona neural fallback (maps each selected voice ID to a unique voice!)
        norm = normalize_lang_code(lang_code, default="ja")
        persona_entry = _DISTINCT_EDGE_VOICE_MAP.get(chosen_voice.lower())
        if persona_entry:
            multi_v, ja_v, rate_adj = persona_entry
            edge_voice = ja_v if norm == "ja" else multi_v
        else:
            edge_voice = str(
                LANGUAGE_MAP.get(norm.lower(), LANGUAGE_MAP["ja"]).get(
                    "fallbackEdgeVoice", "ja-JP-NanamiNeural"
                )
            )
            rate_adj = "+0%"

        try:
            import edge_tts

            communicate = edge_tts.Communicate(text=text, voice=edge_voice, rate=rate_adj)
            audio_chunks = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio" and chunk.get("data"):
                    audio_chunks.extend(chunk["data"])
            if audio_chunks:
                raw_bytes = bytes(audio_chunks)
                return {
                    "voice": chosen_voice,
                    "fallbackVoiceUsed": edge_voice,
                    "style": effective_style,
                    "model": "edge-neural-fallback",
                    "mimeType": "audio/mpeg",
                    "audioBase64": base64.b64encode(raw_bytes).decode("ascii"),
                    "byteLength": len(raw_bytes),
                    "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
                    "provider": "edge-neural-tts",
                }
        except Exception as exc:
            logger.warning("Fallback edge-tts also failed (%s); returning silent WAV.", exc)

        wav_bytes = _generate_tone_fallback_wav()
        return {
            "voice": chosen_voice,
            "style": effective_style,
            "model": "fallback-wav",
            "mimeType": "audio/wav",
            "audioBase64": base64.b64encode(wav_bytes).decode("ascii"),
            "byteLength": len(wav_bytes),
            "latencyMs": round((time.perf_counter() - t0) * 1000, 1),
            "provider": "fallback-wav",
        }

    async def list_voices(
        self,
        *,
        language: Optional[str] = None,
        gender: Optional[str] = None,
        voice_type: str = "all",
        include_catalog: bool = True,
    ) -> Dict[str, Any]:
        """
        Lists curated JA/EN/Multilingual featured Gemini voices plus live voices from
        Gemini's Extended Voice Library (`GET /v1beta/voices`, via SDK or direct REST).
        """
        featured = list(FEATURED_GEMINI_VOICES)
        if gender:
            g_low = gender.lower()
            featured = [v for v in featured if str(v.get("gender", "")).lower() == g_low]
        if language:
            norm_l = normalize_lang_code(language)
            featured = [
                v
                for v in featured
                if norm_l in (v.get("recommendedFor") or [])  # type: ignore[operator]
                or "multilingual" in (v.get("recommendedFor") or [])  # type: ignore[operator]
            ]

        catalog_voices: List[Dict[str, Any]] = []
        if include_catalog:
            types_list = (
                [voice_type]
                if voice_type in ("prebuilt", "prompted", "replicated")
                else ["prebuilt", "prompted"]
            )
            if hasattr(self.client.aio, "voices"):
                try:
                    kwargs: Dict[str, Any] = {"type_": types_list}
                    if language:
                        kwargs["language_code"] = [_lang_to_bcp47(language)]
                    resp = await self.client.aio.voices.list(**kwargs)
                    for v in getattr(resp, "voices", None) or []:
                        v_gender = getattr(v, "gender", None)
                        if gender and v_gender and v_gender.lower() != gender.lower():
                            continue
                        catalog_voices.append(
                            {
                                "id": getattr(v, "id", ""),
                                "displayName": getattr(v, "display_name", None) or getattr(v, "id", ""),
                                "type": getattr(v, "type", "prebuilt"),
                                "gender": v_gender,
                                "languageCode": getattr(v, "language_code", None),
                                "accent": getattr(v, "accent", None),
                                "persona": getattr(v, "persona", None),
                                "description": getattr(v, "description", None),
                            }
                        )
                except Exception as exc:
                    logger.warning("Gemini SDK voices.list warning: %s", exc)
            else:
                # Direct REST fallback for Python environments with google-genai < 2.25
                try:
                    params: List[Tuple[str, str]] = [("type", t) for t in types_list]
                    if language:
                        params.append(("language_code", _lang_to_bcp47(language)))
                    rest_res = await self.http.get(
                        f"{_GEMINI_REST_BASE}/voices",
                        headers={"x-goog-api-key": get_settings().gemini_api_key},
                        params=params,
                    )
                    if rest_res.status_code == 200:
                        for v in rest_res.json().get("voices") or []:
                            v_gender = v.get("gender")
                            if gender and v_gender and str(v_gender).lower() != gender.lower():
                                continue
                            catalog_voices.append(
                                {
                                    "id": v.get("id", ""),
                                    "displayName": v.get("display_name") or v.get("displayName") or v.get("id", ""),
                                    "type": v.get("type", "prebuilt"),
                                    "gender": v_gender,
                                    "languageCode": v.get("language_code") or v.get("languageCode"),
                                    "accent": v.get("accent"),
                                    "persona": v.get("persona"),
                                    "description": v.get("description"),
                                }
                            )
                except Exception as exc:
                    logger.warning("Gemini REST voices.list warning: %s", exc)

        return {
            "defaultVoice": get_settings().default_tts_voice,
            "ttsModels": [
                get_settings().gemini_tts_model,
                get_settings().gemini_tts_hq_model,
            ],
            "featuredCount": len(featured),
            "featuredVoices": featured,
            "catalogCount": len(catalog_voices),
            "catalogVoices": catalog_voices,
        }

    async def preview_voice(
        self,
        *,
        voice: str = "Kore",
        language: str = "ja",
        text: Optional[str] = None,
        style: Optional[str] = "polite, natural, and clear",
        high_quality: bool = False,
    ) -> Dict[str, Any]:
        norm = normalize_lang_code(language, default="ja")
        sample_text = (text or "").strip() or _DEFAULT_PREVIEW_TEXTS.get(
            norm, _DEFAULT_PREVIEW_TEXTS["en"]
        )
        tts = await self.synthesize_speech(
            sample_text,
            lang_code=norm,
            voice=voice,
            style=style,
            high_quality=high_quality,
        )
        return {
            "sampleText": sample_text,
            "language": norm,
            **tts,
        }

    async def create_designed_voice(
        self,
        *,
        display_name: str,
        prompt: str,
        gender: str = "female",
        language_code: str = "ja-JP",
        store: bool = True,
    ) -> Dict[str, Any]:
        """Creates a custom persistent Gemini Voice Design persona (`voice_...`) via SDK or REST."""
        settings = get_settings()
        voice_spec = {
            "model": settings.gemini_tts_hq_model,
            "type": "prompted",
            "display_name": display_name,
            "gender": gender,
            "language_code": language_code,
            "prompted": {"input": prompt},
        }

        if hasattr(self.client.aio, "voices"):
            created = await self.client.aio.voices.create(store=store, voice=voice_spec)
            sample_audio = getattr(created, "sample_audio", None)
            return {
                "id": getattr(created, "id", None),
                "displayName": getattr(created, "display_name", display_name),
                "type": getattr(created, "type", "prompted"),
                "gender": getattr(created, "gender", gender),
                "languageCode": getattr(created, "language_code", language_code),
                "sampleAudio": (
                    {
                        "mimeType": getattr(sample_audio, "mime_type", "audio/wav"),
                        "audioBase64": getattr(sample_audio, "data", None),
                    }
                    if sample_audio and getattr(sample_audio, "data", None)
                    else None
                ),
            }

        rest_res = await self.http.post(
            f"{_GEMINI_REST_BASE}/voices",
            headers=self._rest_headers(include_revision=False),
            json={"store": store, "voice": voice_spec},
        )
        if rest_res.status_code >= 400:
            raise RuntimeError(rest_res.text[:300])
        body = rest_res.json()
        sa = body.get("sample_audio") or body.get("sampleAudio")
        return {
            "id": body.get("id"),
            "displayName": body.get("display_name") or body.get("displayName") or display_name,
            "type": body.get("type", "prompted"),
            "gender": body.get("gender", gender),
            "languageCode": body.get("language_code") or body.get("languageCode") or language_code,
            "sampleAudio": (
                {
                    "mimeType": sa.get("mime_type") or sa.get("mimeType") or "audio/wav",
                    "audioBase64": sa.get("data"),
                }
                if sa and sa.get("data")
                else None
            ),
        }

    async def delete_voice(self, voice_id: str) -> Dict[str, Any]:
        if hasattr(self.client.aio, "voices"):
            await self.client.aio.voices.delete(id=voice_id)
            return {"deleted": True, "id": voice_id}

        rest_res = await self.http.delete(
            f"{_GEMINI_REST_BASE}/voices/{voice_id}",
            headers={"x-goog-api-key": get_settings().gemini_api_key},
        )
        if rest_res.status_code >= 400:
            raise RuntimeError(rest_res.text[:200])
        return {"deleted": True, "id": voice_id}


speech_service = SpeechService()
