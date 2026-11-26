from __future__ import annotations

import base64
import io
import logging
import struct
import time
import wave
from typing import Any, Dict, List, Optional

from google import genai

from app.core.config import FEATURED_GEMINI_VOICES, LANGUAGE_MAP, get_settings
from app.core.japanese import normalize_lang_code

logger = logging.getLogger(__name__)

_DEFAULT_PREVIEW_TEXTS: Dict[str, str] = {
    "ja": "こんにちは。リアルタイム通訳の音声プレビューです。本日の会議もよろしくお願いいたします。",
    "en": "Hello! This is a live voice preview for simultaneous interpretation. Let's get started.",
    "zh": "您好，这是实时同声传译的语音预览。",
    "ko": "안녕하세요. 실시간 통역 음성 미리듣기입니다.",
    "es": "Hola, esta es una vista previa de voz para interpretación simultánea.",
    "fr": "Bonjour, voici un aperçu vocal pour l'interprétation simultanée.",
    "de": "Hallo, dies ist eine Sprachvorschau für die Simultandolmetschung.",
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


class SpeechService:
    """
    Gemini Native Multi-Voice Speech Engine (`gemini-3.8-flash-lite-tts` & `gemini-3.8-flash-tts`):
    - Supports all Gemini prebuilt voices (`Kore`, `Puck`, `Aoede`, `Charon`, `Zephyr`, `Fenrir`,
      `Leda`, `Orus`, native `ja-jp-*` / `en-us-*` Extended Voice Library voices)
    - Supports Gemini Voice Design (`voices.create` custom `voice_...` personas)
    - Supports `speech_metadata` vocal style steering aligned with Japanese/English politeness registers
    - Never speaks untranslated text (Cicada hard rule)
    """

    def __init__(self) -> None:
        self._v1beta_client: Optional[genai.Client] = None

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
            except Exception as exc:
                logger.warning(
                    "Gemini TTS model %s failed for voice '%s' (%s); trying fallback.",
                    tts_model,
                    chosen_voice,
                    str(exc)[:160],
                )

        # Secondary fallback to edge-tts / WAV chime if Gemini TTS is temporarily unreachable
        norm = normalize_lang_code(lang_code, default="ja")
        edge_voice = str(
            LANGUAGE_MAP.get(norm.lower(), LANGUAGE_MAP["ja"]).get(
                "fallbackEdgeVoice", "ja-JP-NanamiNeural"
            )
        )
        try:
            import edge_tts

            communicate = edge_tts.Communicate(text=text, voice=edge_voice)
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
        Gemini's Extended Voice Library (`GET /v1beta/voices`, prebuilt & custom designed voices).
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
            try:
                kwargs: Dict[str, Any] = {}
                if voice_type in ("prebuilt", "prompted", "replicated"):
                    kwargs["type_"] = [voice_type]
                else:
                    kwargs["type_"] = ["prebuilt", "prompted"]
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
                logger.warning("Gemini Voices API list warning: %s", exc)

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
        """Creates a custom persistent Gemini Voice Design persona (`voice_...`)."""
        settings = get_settings()
        created = await self.client.aio.voices.create(
            store=store,
            voice={
                "model": settings.gemini_tts_hq_model,
                "type": "prompted",
                "display_name": display_name,
                "gender": gender,
                "language_code": language_code,
                "prompted": {"input": prompt},
            },
        )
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

    async def delete_voice(self, voice_id: str) -> Dict[str, Any]:
        await self.client.aio.voices.delete(id=voice_id)
        return {"deleted": True, "id": voice_id}


speech_service = SpeechService()
