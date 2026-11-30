from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

from app.models.schemas import JapaneseMetadata, JapaneseRegister, utc_now


class MeetingCreateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=120)
    hostName: Optional[str] = Field(default=None, max_length=60)
    language: str = Field(default="en", description="Single unified language selected by the host.")
    defaultSpeakingLang: Optional[str] = None
    defaultListeningLang: Optional[str] = None
    registerStyle: JapaneseRegister = Field(default="polite")


class ParticipantPresence(BaseModel):
    participantId: str
    userId: Optional[str] = None
    displayName: str
    language: str = Field(
        default="en",
        description="Unified participant language: the language they speak AND the language they hear/read.",
    )
    speakingLang: str = "en"
    listeningLang: str = "en"
    ttsVoice: str = "Kore"
    registerStyle: JapaneseRegister = "polite"
    autoTts: bool = True
    micMuted: bool = False
    camEnabled: bool = False
    screenSharing: bool = False
    isSpeaking: bool = False
    joinedAt: datetime = Field(default_factory=utc_now)


class MeetingUtteranceRecord(BaseModel):
    id: str
    roomCode: str
    speakerId: str
    speakerName: str
    originalText: str
    detectedLang: str
    translations: Dict[str, str] = Field(default_factory=dict)
    jaMeta: Optional[JapaneseMetadata] = None
    createdAt: datetime = Field(default_factory=utc_now)


class MeetingRoomRecord(BaseModel):
    id: str
    roomCode: str
    sessionId: str
    title: str
    hostUserId: Optional[str] = None
    hostName: str = "Host"
    registerStyle: JapaneseRegister = "polite"
    active: bool = True
    createdAt: datetime = Field(default_factory=utc_now)
    endedAt: Optional[datetime] = None
    activeParticipants: List[ParticipantPresence] = Field(default_factory=list)
    utteranceCount: int = 0
