from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, computed_field

from app.core.japanese import apply_line_fixes


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Japanese-English Linguistic Metadata & Options
# ---------------------------------------------------------------------------

JapaneseRegister = Literal["polite", "keigo", "casual", "literal", "natural"]


class JapaneseOptions(BaseModel):
    """Fine-grained controls specifically optimized for Japanese <-> English real-time translation."""

    register_style: JapaneseRegister = Field(
        default="polite",
        description="Target speech register: polite (です/ます), keigo (尊敬語/謙譲語 business), casual (タメ口), or literal.",
    )
    include_romaji: bool = Field(
        default=True,
        description="Include Hepburn romanization when source or target involves Japanese.",
    )
    include_furigana: bool = Field(
        default=True,
        description="Include Kanji reading hints (e.g. 日本語[にほんご]) when Japanese text is present.",
    )
    auto_bidirectional_ja_en: bool = Field(
        default=True,
        description="Automatically flip between Japanese and English when detected language matches target.",
    )
    domain_context: str = Field(
        default="general",
        description="Domain context hint (e.g., general, business_meeting, engineering, medical, media).",
    )


class JapaneseMetadata(BaseModel):
    """Optional Japanese linguistic annotations attached to translations and transcript lines."""

    romaji: Optional[str] = None
    furigana: Optional[str] = None
    detected_politeness: Optional[str] = None
    subject_inferred: Optional[str] = Field(
        default=None,
        description="Clarifies omitted Japanese subject/pronoun inferred from meeting context.",
    )
    key_terms: List[Dict[str, str]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Cicada Core Models (compatible with Cicada SessionStore & Notes.swift / Models.cs)
# ---------------------------------------------------------------------------


class LineFix(BaseModel):
    """A word ASR got wrong in a finished line (Cicada LineFix)."""

    model_config = ConfigDict(populate_by_name=True)

    ask: Optional[bool] = None
    from_text: str = Field(alias="from", serialization_alias="from")
    off: Optional[bool] = None
    to_text: str = Field(alias="to", serialization_alias="to")
    user: Optional[bool] = None

    @property
    def applied(self) -> bool:
        return self.ask is not True and self.off is not True


class TranscriptLine(BaseModel):
    """Single bilingual utterance in a Cicada session record."""

    model_config = ConfigDict(populate_by_name=True)

    id: str = Field(description="'h<n>-0' for heard lines, 'm<n>' for user mic lines.")
    speaker: str = Field(default="them", description="'them' (system/counterpart) or 'me' (microphone).")
    src: str
    srcLang: str
    dst: Optional[str] = None
    dstLang: str = ""
    t: float = Field(default=0.0, description="Seconds from the start of the session.")
    via: Optional[str] = Field(default=None, description="'system', 'room', 'mic', or 'upload'.")
    voice: Optional[int] = None
    fixes: Optional[List[LineFix]] = None
    jaMeta: Optional[JapaneseMetadata] = None

    @computed_field
    @property
    def shown(self) -> str:
        if not self.fixes:
            return self.src
        raw_fixes = [
            {
                "from": f.from_text,
                "to": f.to_text,
                "ask": f.ask,
                "off": f.off,
                "user": f.user,
            }
            for f in self.fixes
        ]
        return apply_line_fixes(self.src, raw_fixes)


class FishboneBranch(BaseModel):
    label: str
    detail: str = ""
    support: int = 1
    t: Optional[float] = None


class Fishbone(BaseModel):
    question: str
    branches: List[FishboneBranch] = Field(default_factory=list)


class NoteTopic(BaseModel):
    title: str
    summary: str = ""
    start: float = 0.0
    points: List[str] = Field(default_factory=list)
    pointTimes: Optional[List[Optional[float]]] = None
    fishbone: Optional[Fishbone] = None


class NoteItem(BaseModel):
    text: str
    owner: Optional[str] = None
    support: int = 1
    t: Optional[float] = None


class NoteTerm(BaseModel):
    name: str
    heard: List[str] = Field(default_factory=list)
    note: str = ""
    reading: Optional[str] = None
    translation: Optional[str] = None


class MeetingNotes(BaseModel):
    """Cicada structured live & post-meeting AI notes."""

    title: Optional[str] = None
    summary: str = ""
    covered: int = 0
    final: bool = False
    topics: List[NoteTopic] = Field(default_factory=list)
    conclusions: List[NoteItem] = Field(default_factory=list)
    todos: List[NoteItem] = Field(default_factory=list)
    terms: List[NoteTerm] = Field(default_factory=list)
    updatedAt: Optional[datetime] = None


class VoiceGuess(BaseModel):
    name: str
    evidence: str = ""


class SessionRecord(BaseModel):
    """Complete Cicada-compatible bilingual meeting/stream record stored in MongoDB."""

    id: str
    title: str = "Untitled Bilingual Session"
    renamed: Optional[bool] = None
    startedAt: datetime = Field(default_factory=utc_now)
    endedAt: Optional[datetime] = None
    hasAudio: bool = False
    room: Optional[bool] = None
    importing: Optional[bool] = None
    sourceFile: Optional[str] = None
    sourceLang: str = "auto"
    targetLang: str = "ja"
    notesLang: str = "en"
    primaryLangs: List[str] = Field(default_factory=lambda: ["ja", "en"])
    ttsVoice: str = Field(
        default="Kore",
        description="Selected Gemini voice ID/name for simultaneous interpreting (e.g. 'Kore', 'Puck', 'Aoede', 'Charon', 'ja-jp-advisor-2', or custom 'voice_...').",
    )
    ttsStyle: Optional[str] = Field(
        default=None,
        description="Optional vocal delivery style passed via Gemini speech_metadata.",
    )
    japaneseOptions: JapaneseOptions = Field(default_factory=JapaneseOptions)
    lines: List[TranscriptLine] = Field(default_factory=list)
    notes: Optional[MeetingNotes] = None
    voiceNames: Dict[str, str] = Field(default_factory=dict)
    voiceGuesses: Dict[str, VoiceGuess] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Glossary / Custom Vocabulary Models
# ---------------------------------------------------------------------------


class GlossaryEntry(BaseModel):
    id: str
    term: str = Field(description="Canonical term or proper noun (e.g. 'Morpho', '新幹線', ' Tanaka-san').")
    sourceLang: str = "ja"
    targetLang: str = "en"
    translation: str = Field(default="", description="Preferred target-language translation.")
    reading: Optional[str] = Field(default=None, description="Kana reading / Furigana or pronunciation.")
    heard: List[str] = Field(
        default_factory=list,
        description="Common ASR mishearings or homophones automatically fixed to `term`.",
    )
    note: str = ""
    sessionId: Optional[str] = Field(
        default=None,
        description="None for global workspace glossary; set to scope to a specific session.",
    )
    priority: int = 1
    createdAt: datetime = Field(default_factory=utc_now)


class GlossaryCreateRequest(BaseModel):
    term: str
    sourceLang: str = "ja"
    targetLang: str = "en"
    translation: str = ""
    reading: Optional[str] = None
    heard: List[str] = Field(default_factory=list)
    note: str = ""
    sessionId: Optional[str] = None
    priority: int = 1


# ---------------------------------------------------------------------------
# API Request / Response Payloads
# ---------------------------------------------------------------------------


class TranslateTextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)
    sourceLang: str = Field(default="auto", description="'auto', 'ja', 'en', or any ISO language code.")
    targetLang: str = Field(default="ja", description="Desired target language code (default 'ja').")
    partial: bool = Field(
        default=False,
        description="Set true for ultra-low-latency interim subtitle translation.",
    )
    sessionId: Optional[str] = Field(
        default=None,
        description="Optional session ID to pull conversation context and glossary terms.",
    )
    speaker: str = Field(default="them")
    japaneseOptions: JapaneseOptions = Field(default_factory=JapaneseOptions)


class TranslateTextResponse(BaseModel):
    sourceText: str
    shownText: str
    translatedText: str
    detectedSourceLang: str
    targetLang: str
    partial: bool = False
    fixes: List[LineFix] = Field(default_factory=list)
    jaMeta: Optional[JapaneseMetadata] = None
    latencyMs: float = 0.0
    cached: bool = False


class BatchTranslateItem(BaseModel):
    id: Optional[str] = None
    text: str
    sourceLang: str = "auto"


class BatchTranslateRequest(BaseModel):
    items: List[BatchTranslateItem] = Field(..., min_length=1, max_length=50)
    targetLang: str = "ja"
    sessionId: Optional[str] = None
    japaneseOptions: JapaneseOptions = Field(default_factory=JapaneseOptions)


class SessionCreateRequest(BaseModel):
    title: Optional[str] = None
    sourceLang: str = "auto"
    targetLang: str = "ja"
    notesLang: str = "en"
    room: bool = False
    primaryLangs: List[str] = Field(default_factory=lambda: ["ja", "en"])
    ttsVoice: str = "Kore"
    ttsStyle: Optional[str] = None
    japaneseOptions: JapaneseOptions = Field(default_factory=JapaneseOptions)


class SessionUpdateRequest(BaseModel):
    title: Optional[str] = None
    sourceLang: Optional[str] = None
    targetLang: Optional[str] = None
    notesLang: Optional[str] = None
    ttsVoice: Optional[str] = None
    ttsStyle: Optional[str] = None
    japaneseOptions: Optional[JapaneseOptions] = None
    voiceNames: Optional[Dict[str, str]] = None


class AddUtteranceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=10000)
    sourceLang: str = "auto"
    targetLang: Optional[str] = None
    speaker: str = "them"
    via: Optional[str] = "system"
    voice: Optional[int] = None
    t: Optional[float] = None
    autoTranslate: bool = True
    detectFixes: bool = True


class ApplyFixRequest(BaseModel):
    lineId: Optional[str] = Field(
        default=None,
        description="Specific line ID to fix, or omit with `applyAll=True` to batch-fix across the session.",
    )
    fromText: str = Field(alias="from", default="")
    toText: str = Field(alias="to", default="")
    action: Literal["apply", "confirm", "reject"] = "apply"
    applyAll: bool = Field(
        default=False,
        description="Batch-apply correction across all matching lines in the session and add to glossary.",
    )
    retranslate: bool = Field(
        default=True,
        description="Re-translate updated lines using the corrected text.",
    )

    model_config = ConfigDict(populate_by_name=True)


class GenerateNotesRequest(BaseModel):
    language: Optional[str] = Field(
        default=None,
        description="Language in which to write structured meeting notes (e.g. 'en' or 'ja').",
    )
    final: bool = Field(
        default=False,
        description="False for live incremental meeting notes; True for end-of-meeting comprehensive notes.",
    )


class SpeakInterpretRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    sourceLang: str = "auto"
    targetLang: str = "ja"
    sessionId: Optional[str] = None
    voice: Optional[str] = Field(
        default=None,
        description="Gemini voice name/ID (e.g. 'Kore', 'Puck', 'Aoede', 'Charon', 'Zephyr', 'Fenrir', 'ja-jp-advisor-2', or custom 'voice_...').",
    )
    voiceGender: Literal["female", "male"] = "female"
    voiceStyle: Optional[str] = Field(
        default=None,
        description="Optional Gemini speech_metadata delivery style (e.g. 'polite and clear', 'warm and friendly').",
    )
    highQualityTts: bool = Field(
        default=False,
        description="Use gemini-3.8-flash-tts instead of ultra-low-latency gemini-3.8-flash-lite-tts.",
    )
    japaneseOptions: JapaneseOptions = Field(default_factory=JapaneseOptions)
    synthesizeAudio: bool = True


class VoicePreviewRequest(BaseModel):
    voice: str = Field(default="Kore", description="Gemini voice ID or name to audition.")
    language: str = Field(default="ja", description="Sample language code ('ja', 'en', etc.).")
    text: Optional[str] = Field(
        default=None,
        description="Optional custom sample sentence; defaults to a natural JA or EN greeting.",
    )
    style: Optional[str] = Field(default="polite, natural, and clear")
    highQuality: bool = False


class VoiceDesignCreateRequest(BaseModel):
    displayName: str = Field(..., min_length=1, max_length=80)
    prompt: str = Field(
        ...,
        min_length=10,
        max_length=600,
        description="1-2 sentence vocal persona description (age, timbre, accent, baseline delivery).",
    )
    gender: Literal["female", "male", "neutral"] = "female"
    languageCode: str = Field(
        default="ja-JP",
        description="BCP-47 language tag such as 'ja-JP' or 'en-US'.",
    )
    store: bool = True


class ShareCreateRequest(BaseModel):
    scope: Literal["notes", "full"] = "full"
    days: Literal[7, 30, 365] = 7
    password: Optional[str] = Field(default=None, min_length=4, max_length=128)


class ShareUnlockRequest(BaseModel):
    password: Optional[str] = None


# ---------------------------------------------------------------------------
# User Authentication Schemas (Unique Email + Username + Password)
# ---------------------------------------------------------------------------

import re

_EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


class UserSignupRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=50)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=6, max_length=128)
    preferredLanguage: str = Field(default="en", max_length=16)

    def model_post_init(self, __context: Any) -> None:
        clean_email = self.email.strip().lower()
        if not _EMAIL_REGEX.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        object.__setattr__(self, "email", clean_email)
        clean_user = self.username.strip()
        if len(clean_user) < 2:
            raise ValueError("Username must be at least 2 characters.")
        object.__setattr__(self, "username", clean_user)


class UserLoginRequest(BaseModel):
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)

    def model_post_init(self, __context: Any) -> None:
        clean_email = self.email.strip().lower()
        if not _EMAIL_REGEX.match(clean_email):
            raise ValueError("Please enter a valid email address.")
        object.__setattr__(self, "email", clean_email)


class UserProfileUpdateRequest(BaseModel):
    username: Optional[str] = Field(default=None, min_length=2, max_length=50)
    preferredLanguage: Optional[str] = Field(default=None, max_length=16)


class AdminUserCreateRequest(UserSignupRequest):
    role: Literal["admin", "user"] = "user"


class AdminUserUpdateRequest(BaseModel):
    username: Optional[str] = Field(default=None, min_length=2, max_length=50)
    role: Optional[Literal["admin", "user"]] = None
    isActive: Optional[bool] = None
    preferredLanguage: Optional[str] = None
    newPassword: Optional[str] = Field(default=None, min_length=6, max_length=128)


class PlatformSettingsModel(BaseModel):
    defaultLanguage: str = "en"
    defaultVoice: str = "Kore"
    defaultRegister: JapaneseRegister = "polite"
    allowGuestJoin: bool = True
    autoNotesInterval: int = 6
    announcementBanner: str = ""


class UserPublic(BaseModel):
    id: str
    username: str
    email: str
    role: Literal["admin", "user"] = "user"
    isActive: bool = True
    preferredLanguage: str = "en"
    createdAt: datetime


class AuthTokenResponse(BaseModel):
    accessToken: str
    tokenType: str = "bearer"
    expiresIn: int
    user: UserPublic
