from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.core.japanese import (
    expand_glossary_variants,
    normalize_for_search,
    normalize_lang_code,
)
from app.models.schemas import (
    LineFix,
    MeetingNotes,
    NoteTerm,
    SessionCreateRequest,
    SessionRecord,
    SessionUpdateRequest,
    TranscriptLine,
    utc_now,
)


def _merge_note_terms(old_terms: Sequence[NoteTerm], next_terms: Sequence[NoteTerm]) -> List[NoteTerm]:
    """
    Mirrors Cicada's NoteTerm.KeepingOrder + NoteTerm.Ordered:
    Preserves prior ordering so glossary chips don't jump on live updates, placing corrected
    ASR spellings (`heard` non-empty) ahead of plain definitions.
    """
    rank = {t.name: idx for idx, t in enumerate(old_terms)}
    indexed = list(enumerate(next_terms))
    indexed.sort(key=lambda pair: (rank.get(pair[1].name, len(old_terms) + pair[0]), pair[0]))
    ordered = [pair[1] for pair in indexed]
    with_heard = [t for t in ordered if t.heard]
    without_heard = [t for t in ordered if not t.heard]
    return with_heard + without_heard


class SessionRepository:
    def __init__(self, db: AsyncIOMotorDatabase) -> None:
        self.col = db["sessions"]

    async def create_session(
        self, req: SessionCreateRequest, user_id: Optional[str] = None
    ) -> SessionRecord:
        now = utc_now()
        sid = f"ses_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        title = (req.title or "").strip()
        renamed = bool(title)
        if not title:
            title = f"Bilingual Session ({now.strftime('%Y-%m-%d %H:%M')})"

        record = SessionRecord(
            id=sid,
            title=title,
            renamed=True if renamed else None,
            startedAt=now,
            room=True if req.room else None,
            sourceLang=normalize_lang_code(req.sourceLang, default="auto"),
            targetLang=normalize_lang_code(req.targetLang, default="ja"),
            notesLang=normalize_lang_code(req.notesLang, default="en"),
            primaryLangs=[normalize_lang_code(x) for x in (req.primaryLangs or ["ja", "en"])],
            ttsVoice=(req.ttsVoice or "Kore").strip(),
            ttsStyle=req.ttsStyle,
            japaneseOptions=req.japaneseOptions,
            lines=[],
        )
        doc = record.model_dump(mode="json", by_alias=True)
        doc["_undoStack"] = []
        if user_id:
            doc["userId"] = user_id
        await self.col.insert_one(doc)
        return record

    async def import_cicada_record(self, raw_doc: Dict[str, Any]) -> SessionRecord:
        """Imports a Cicada Mac/Windows `session.json` document directly into MongoDB."""
        payload = dict(raw_doc)
        if not payload.get("id"):
            payload["id"] = f"ses_import_{uuid.uuid4().hex[:8]}"
        record = SessionRecord.model_validate(payload)
        doc = record.model_dump(mode="json", by_alias=True)
        doc["_undoStack"] = []
        await self.col.replace_one({"id": record.id}, doc, upsert=True)
        return record

    async def get_session(self, session_id: str) -> Optional[SessionRecord]:
        doc = await self.col.find_one({"id": session_id}, {"_id": 0, "_undoStack": 0})
        if not doc:
            return None
        return SessionRecord.model_validate(doc)

    async def list_sessions(
        self,
        limit: int = 50,
        skip: int = 0,
        active_only: bool = False,
        user_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query: Dict[str, Any] = {"endedAt": None} if active_only else {}
        if user_id:
            query["userId"] = user_id
        cursor = (
            self.col.find(query, {"_id": 0, "_undoStack": 0})
            .sort("startedAt", -1)
            .skip(skip)
            .limit(limit)
        )
        docs = await cursor.to_list(length=limit)
        summaries: List[Dict[str, Any]] = []
        for d in docs:
            lines = d.get("lines") or []
            notes = d.get("notes") or {}
            summaries.append(
                {
                    "id": d["id"],
                    "title": d.get("title", ""),
                    "startedAt": d.get("startedAt"),
                    "endedAt": d.get("endedAt"),
                    "sourceLang": d.get("sourceLang", "auto"),
                    "targetLang": d.get("targetLang", "ja"),
                    "primaryLangs": d.get("primaryLangs", ["ja", "en"]),
                    "lineCount": len(lines),
                    "hasNotes": bool(notes.get("summary") or notes.get("topics")),
                    "summaryPreview": (notes.get("summary") or "")[:200],
                }
            )
        return summaries

    async def update_session(
        self, session_id: str, req: SessionUpdateRequest
    ) -> Optional[SessionRecord]:
        updates: Dict[str, Any] = {}
        if req.title is not None:
            updates["title"] = req.title.strip()
            updates["renamed"] = True
        if req.sourceLang is not None:
            updates["sourceLang"] = normalize_lang_code(req.sourceLang, default="auto")
        if req.targetLang is not None:
            updates["targetLang"] = normalize_lang_code(req.targetLang, default="ja")
        if req.notesLang is not None:
            updates["notesLang"] = normalize_lang_code(req.notesLang, default="en")
        if req.ttsVoice is not None:
            updates["ttsVoice"] = req.ttsVoice.strip()
        if req.ttsStyle is not None:
            updates["ttsStyle"] = req.ttsStyle
        if req.japaneseOptions is not None:
            updates["japaneseOptions"] = req.japaneseOptions.model_dump(mode="json")
        if req.voiceNames is not None:
            updates["voiceNames"] = req.voiceNames

        if updates:
            await self.col.update_one({"id": session_id}, {"$set": updates})
        return await self.get_session(session_id)

    async def end_session(self, session_id: str) -> Optional[SessionRecord]:
        now_iso = utc_now().isoformat()
        await self.col.update_one(
            {"id": session_id, "endedAt": None}, {"$set": {"endedAt": now_iso}}
        )
        return await self.get_session(session_id)

    async def delete_session(self, session_id: str) -> bool:
        res = await self.col.delete_one({"id": session_id})
        return res.deleted_count > 0

    async def append_line(
        self,
        session_id: str,
        *,
        src: str,
        src_lang: str,
        dst: Optional[str],
        dst_lang: str,
        speaker: str = "them",
        via: Optional[str] = "system",
        voice: Optional[int] = None,
        t: Optional[float] = None,
        fixes: Optional[List[LineFix]] = None,
        ja_meta: Optional[Any] = None,
    ) -> Optional[TranscriptLine]:
        doc = await self.col.find_one({"id": session_id}, {"startedAt": 1, "lines": 1})
        if not doc:
            return None

        existing_lines: List[Dict[str, Any]] = doc.get("lines") or []
        seq = len(existing_lines) + 1
        line_id = f"m{seq}" if speaker == "me" else f"h{seq}-0"

        if t is None:
            started_raw = doc.get("startedAt")
            if isinstance(started_raw, str):
                started_dt = datetime.fromisoformat(started_raw.replace("Z", "+00:00"))
            elif isinstance(started_raw, datetime):
                started_dt = (
                    started_raw
                    if started_raw.tzinfo
                    else started_raw.replace(tzinfo=timezone.utc)
                )
            else:
                started_dt = utc_now()
            t = max(0.0, round((utc_now() - started_dt).total_seconds(), 2))

        line = TranscriptLine(
            id=line_id,
            speaker=speaker,
            src=src,
            srcLang=src_lang,
            dst=dst,
            dstLang=dst_lang,
            t=t,
            via=via,
            voice=voice,
            fixes=fixes or None,
            jaMeta=ja_meta,
        )
        line_doc = line.model_dump(mode="json", by_alias=True, exclude={"shown"})
        await self.col.update_one({"id": session_id}, {"$push": {"lines": line_doc}})
        return line

    async def apply_fix_and_snapshot(
        self,
        session_id: str,
        *,
        line_id: Optional[str],
        from_text: str,
        to_text: str,
        action: str = "apply",
        apply_all: bool = False,
    ) -> List[TranscriptLine]:
        """Applies, confirms, or rejects ASR fixes with full undo stack persistence."""
        doc = await self.col.find_one({"id": session_id})
        if not doc:
            return []

        raw_lines: List[Dict[str, Any]] = doc.get("lines") or []
        undo_stack: List[Any] = doc.get("_undoStack") or []
        # Save deep copy snapshot (capped at last 20 operations)
        snapshot = [dict(l) for l in raw_lines]
        modified_lines: List[TranscriptLine] = []

        for idx, raw_line in enumerate(raw_lines):
            lid = raw_line.get("id")
            if not apply_all and line_id and lid != line_id:
                continue

            line_obj = TranscriptLine.model_validate(raw_line)
            current_fixes = list(line_obj.fixes or [])
            changed = False

            if action == "confirm":
                for i, fx in enumerate(current_fixes):
                    if fx.from_text == from_text and (not to_text or fx.to_text == to_text):
                        current_fixes[i] = LineFix(
                            **{
                                "from": fx.from_text,
                                "to": to_text or fx.to_text,
                                "user": True,
                            }
                        )
                        changed = True
            elif action == "reject":
                for i, fx in enumerate(current_fixes):
                    if fx.from_text == from_text:
                        current_fixes[i] = LineFix(
                            **{"from": fx.from_text, "to": fx.to_text, "off": True}
                        )
                        changed = True
            else:
                # Apply custom or batch fix if line contains `from_text`
                if from_text and from_text in line_obj.shown or from_text in line_obj.src:
                    # Replace existing fix for same `from_text` unless user-locked differently
                    updated_existing = False
                    for i, fx in enumerate(current_fixes):
                        if fx.from_text == from_text:
                            current_fixes[i] = LineFix(
                                **{"from": from_text, "to": to_text, "user": True}
                            )
                            updated_existing = True
                            changed = True
                    if not updated_existing:
                        current_fixes.append(
                            LineFix(**{"from": from_text, "to": to_text, "user": True})
                        )
                        changed = True

            if changed:
                line_obj.fixes = current_fixes
                raw_lines[idx] = line_obj.model_dump(
                    mode="json", by_alias=True, exclude={"shown"}
                )
                modified_lines.append(line_obj)

        if modified_lines:
            undo_stack = (undo_stack + [snapshot])[-20:]
            await self.col.update_one(
                {"id": session_id},
                {"$set": {"lines": raw_lines, "_undoStack": undo_stack}},
            )
        return modified_lines

    async def update_line_translations(
        self, session_id: str, translations_by_id: Dict[str, Dict[str, Any]]
    ) -> None:
        if not translations_by_id:
            return
        doc = await self.col.find_one({"id": session_id}, {"lines": 1})
        if not doc:
            return
        raw_lines: List[Dict[str, Any]] = doc.get("lines") or []
        for idx, rl in enumerate(raw_lines):
            lid = rl.get("id")
            if lid in translations_by_id:
                rl.update(translations_by_id[lid])
                raw_lines[idx] = rl
        await self.col.update_one({"id": session_id}, {"$set": {"lines": raw_lines}})

    async def undo_last_fix(self, session_id: str) -> Optional[SessionRecord]:
        doc = await self.col.find_one({"id": session_id})
        if not doc:
            return None
        undo_stack: List[Any] = doc.get("_undoStack") or []
        if not undo_stack:
            return await self.get_session(session_id)
        restored_lines = undo_stack.pop()
        await self.col.update_one(
            {"id": session_id},
            {"$set": {"lines": restored_lines, "_undoStack": undo_stack}},
        )
        return await self.get_session(session_id)

    async def save_notes(
        self,
        session_id: str,
        notes: MeetingNotes,
        voice_guesses: Optional[Dict[str, Dict[str, str]]] = None,
    ) -> Optional[MeetingNotes]:
        doc = await self.col.find_one(
            {"id": session_id}, {"notes": 1, "renamed": 1, "title": 1}
        )
        if not doc:
            return None
        prev_raw = doc.get("notes")
        if prev_raw:
            prev_notes = MeetingNotes.model_validate(prev_raw)
            notes.terms = _merge_note_terms(prev_notes.terms, notes.terms)
        else:
            notes.terms = _merge_note_terms([], notes.terms)

        notes.updatedAt = utc_now()
        updates: Dict[str, Any] = {"notes": notes.model_dump(mode="json")}
        if notes.title and not doc.get("renamed"):
            updates["title"] = notes.title
        if voice_guesses:
            updates["voiceGuesses"] = voice_guesses

        await self.col.update_one({"id": session_id}, {"$set": updates})
        return notes

    async def search_session_lines(
        self,
        session_id: str,
        query: str,
        extra_glossary: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        session = await self.get_session(session_id)
        if not session:
            return {"query": query, "expandedTerms": [], "matches": []}

        note_terms = [
            t.model_dump(mode="json") for t in (session.notes.terms if session.notes else [])
        ]
        all_terms = note_terms + (extra_glossary or [])
        needles = expand_glossary_variants(query, all_terms)
        if not needles:
            return {"query": query, "expandedTerms": [], "matches": []}

        matches: List[Dict[str, Any]] = []
        for line in session.lines:
            fields_to_check = {
                "shown": normalize_for_search(line.shown),
                "src": normalize_for_search(line.src),
                "dst": normalize_for_search(line.dst or ""),
                "romaji": normalize_for_search(line.jaMeta.romaji if line.jaMeta and line.jaMeta.romaji else ""),
                "furigana": normalize_for_search(line.jaMeta.furigana if line.jaMeta and line.jaMeta.furigana else ""),
            }
            matched_in = [
                fname
                for fname, fval in fields_to_check.items()
                if fval and any(n in fval for n in needles)
            ]
            if matched_in:
                matches.append(
                    {
                        "lineId": line.id,
                        "t": line.t,
                        "speaker": line.speaker,
                        "shown": line.shown,
                        "dst": line.dst,
                        "srcLang": line.srcLang,
                        "dstLang": line.dstLang,
                        "matchedFields": matched_in,
                    }
                )

        return {
            "sessionId": session_id,
            "query": query,
            "expandedTerms": needles,
            "count": len(matches),
            "matches": matches,
        }
