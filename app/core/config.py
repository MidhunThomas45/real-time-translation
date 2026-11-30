from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


FEATURED_GEMINI_VOICES: List[Dict[str, object]] = [
    {
        "id": "Kore",
        "displayName": "Kore",
        "gender": "female",
        "persona": "Firm, Clear & Professional Interpreter",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Puck",
        "displayName": "Puck",
        "gender": "male",
        "persona": "Upbeat, Natural & Conversational",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Aoede",
        "displayName": "Aoede",
        "gender": "female",
        "persona": "Breezy, Articulate Host & Presenter",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Charon",
        "displayName": "Charon",
        "gender": "male",
        "persona": "Calm, Informative News & Executive Speaker",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Zephyr",
        "displayName": "Zephyr",
        "gender": "female",
        "persona": "Bright, Friendly & Warm",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Fenrir",
        "displayName": "Fenrir",
        "gender": "male",
        "persona": "Dynamic, Expressive & Energetic",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Leda",
        "displayName": "Leda",
        "gender": "female",
        "persona": "Youthful, Clear & Polite",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "Orus",
        "displayName": "Orus",
        "gender": "male",
        "persona": "Steady, Confident Business Advisor",
        "recommendedFor": ["ja", "en", "multilingual"],
        "type": "prebuilt",
    },
    {
        "id": "ja-jp-advisor-2",
        "displayName": "Japanese Native Advisor (Female)",
        "gender": "female",
        "persona": "High-Trust Native Japanese Business Speaker",
        "languageCode": "ja-JP",
        "recommendedFor": ["ja"],
        "type": "prebuilt",
    },
    {
        "id": "ja-jp-advisor-1",
        "displayName": "Japanese Native Advisor (Male)",
        "gender": "male",
        "persona": "Authoritative Native Japanese Business Speaker",
        "languageCode": "ja-JP",
        "recommendedFor": ["ja"],
        "type": "prebuilt",
    },
    {
        "id": "en-us-advisor-1",
        "displayName": "English Executive Advisor (Female)",
        "gender": "female",
        "persona": "High-Trust English Meeting Advisor",
        "languageCode": "en-US",
        "recommendedFor": ["en"],
        "type": "prebuilt",
    },
    {
        "id": "achird",
        "displayName": "Achird",
        "gender": "male",
        "persona": "Friendly Companion & Peer",
        "languageCode": "en-US",
        "recommendedFor": ["en", "ja"],
        "type": "prebuilt",
    },
]


SUPPORTED_LANGUAGES: List[Dict[str, object]] = [
    {
        "code": "ja",
        "bcp47": "ja-JP",
        "name": "Japanese",
        "nativeName": "日本語",
        "primary": True,
        "defaultVoiceFemale": "Kore",
        "defaultVoiceMale": "Puck",
        "nativeVoices": ["ja-jp-advisor-2", "ja-jp-advisor-1", "Kore", "Puck", "Aoede", "Charon"],
        "fallbackEdgeVoice": "ja-JP-NanamiNeural",
        "supportsRegisters": ["polite", "keigo", "casual", "literal"],
    },
    {
        "code": "en",
        "bcp47": "en-US",
        "name": "English",
        "nativeName": "English",
        "primary": True,
        "defaultVoiceFemale": "Aoede",
        "defaultVoiceMale": "Charon",
        "nativeVoices": ["Aoede", "Charon", "Kore", "Puck", "Zephyr", "Fenrir", "en-us-advisor-1"],
        "fallbackEdgeVoice": "en-US-JennyNeural",
        "supportsRegisters": ["natural", "formal", "concise", "literal"],
    },
    {"code": "zh", "bcp47": "zh-CN", "name": "Chinese (Simplified)", "nativeName": "简体中文", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "zh-CN-XiaoxiaoNeural"},
    {"code": "zh-TW", "bcp47": "zh-TW", "name": "Chinese (Traditional)", "nativeName": "繁體中文", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "zh-TW-HsiaoChenNeural"},
    {"code": "ko", "bcp47": "ko-KR", "name": "Korean", "nativeName": "한국어", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "ko-KR-SunHiNeural"},
    {"code": "es", "bcp47": "es-ES", "name": "Spanish", "nativeName": "Español", "primary": False, "defaultVoiceFemale": "Aoede", "defaultVoiceMale": "Charon", "fallbackEdgeVoice": "es-ES-ElviraNeural"},
    {"code": "fr", "bcp47": "fr-FR", "name": "French", "nativeName": "Français", "primary": False, "defaultVoiceFemale": "Aoede", "defaultVoiceMale": "Charon", "fallbackEdgeVoice": "fr-FR-DeniseNeural"},
    {"code": "de", "bcp47": "de-DE", "name": "German", "nativeName": "Deutsch", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Orus", "fallbackEdgeVoice": "de-DE-KatjaNeural"},
    {"code": "hi", "bcp47": "hi-IN", "name": "Hindi", "nativeName": "हिन्दी", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "hi-IN-SwaraNeural"},
    {"code": "pt", "bcp47": "pt-BR", "name": "Portuguese", "nativeName": "Português", "primary": False, "defaultVoiceFemale": "Zephyr", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "pt-BR-FranciscaNeural"},
    {"code": "it", "bcp47": "it-IT", "name": "Italian", "nativeName": "Italiano", "primary": False, "defaultVoiceFemale": "Aoede", "defaultVoiceMale": "Fenrir", "fallbackEdgeVoice": "it-IT-ElsaNeural"},
    {"code": "ru", "bcp47": "ru-RU", "name": "Russian", "nativeName": "Русский", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Charon", "fallbackEdgeVoice": "ru-RU-SvetlanaNeural"},
    {"code": "vi", "bcp47": "vi-VN", "name": "Vietnamese", "nativeName": "Tiếng Việt", "primary": False, "defaultVoiceFemale": "Leda", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "vi-VN-HoaiMyNeural"},
    {"code": "th", "bcp47": "th-TH", "name": "Thai", "nativeName": "ไทย", "primary": False, "defaultVoiceFemale": "Zephyr", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "th-TH-PremwadeeNeural"},
    {"code": "id", "bcp47": "id-ID", "name": "Indonesian", "nativeName": "Bahasa Indonesia", "primary": False, "defaultVoiceFemale": "Zephyr", "defaultVoiceMale": "Puck", "fallbackEdgeVoice": "id-ID-GadisNeural"},
    {"code": "ar", "bcp47": "ar-001", "name": "Arabic", "nativeName": "العربية", "primary": False, "defaultVoiceFemale": "Kore", "defaultVoiceMale": "Orus", "fallbackEdgeVoice": "ar-SA-ZariyahNeural"},
]

LANGUAGE_MAP: Dict[str, Dict[str, object]] = {
    str(item["code"]).lower(): item for item in SUPPORTED_LANGUAGES
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Cicada Real-Time Translation Backend", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")

    mongodb_url: str = Field(default="mongodb://localhost:27017", alias="MONGODB_URL")
    mongodb_db_name: str = Field(default="cicada_translation", alias="MONGODB_DB_NAME")
    mongodb_fallback_in_memory: bool = Field(default=True, alias="MONGODB_FALLBACK_IN_MEMORY")

    gemini_api_key: str = Field(
        default="",
        alias="GEMINI_API_KEY",
    )
    gemini_vertexai: bool = Field(default=False, alias="GEMINI_VERTEXAI")
    gemini_fast_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_notes_model: str = Field(default="gemini-4-hydrogen", alias="GEMINI_NOTES_MODEL")
    gemini_audio_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_AUDIO_MODEL")
    gemini_tts_model: str = Field(default="gemini-3.8-flash-lite-tts", alias="GEMINI_TTS_MODEL")
    gemini_tts_hq_model: str = Field(default="gemini-3.8-flash-tts", alias="GEMINI_TTS_HQ_MODEL")
    default_tts_voice: str = Field(default="Kore", alias="DEFAULT_TTS_VOICE")

    default_source_lang: str = Field(default="auto", alias="DEFAULT_SOURCE_LANG")
    default_target_lang: str = Field(default="ja", alias="DEFAULT_TARGET_LANG")
    primary_languages: str = Field(default="ja,en", alias="PRIMARY_LANGUAGES")
    auto_notes_line_interval: int = Field(default=6, alias="AUTO_NOTES_LINE_INTERVAL")

    jwt_secret_key: str = Field(default="cicada-local-dev-jwt-signing-key-change-in-prod", alias="JWT_SECRET_KEY")
    jwt_expire_minutes: int = Field(default=10080, alias="JWT_EXPIRE_MINUTES")

    @property
    def primary_language_list(self) -> List[str]:
        langs = [x.strip().lower() for x in self.primary_languages.split(",") if x.strip()]
        return langs or ["ja", "en"]

    @property
    def use_vertexai_express(self) -> bool:
        return bool(self.gemini_vertexai)


@lru_cache
def get_settings() -> Settings:
    return Settings()
