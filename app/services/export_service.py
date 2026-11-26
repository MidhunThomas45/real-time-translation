from __future__ import annotations

import json
from typing import Any, Dict

from app.models.schemas import SessionRecord


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _format_vtt_timestamp(seconds: float) -> str:
    return _format_srt_timestamp(seconds).replace(",", ".")


class ExportService:
    """Exports bilingual session records into Cicada JSON, Markdown, SRT, and WebVTT."""

    @staticmethod
    def to_cicada_json(session: SessionRecord) -> str:
        """
        Produces a clean Cicada `session.json` compatible payload (sorted keys, omitting nulls
        for optional fields just like Swift/C# Cicada records).
        """
        raw: Dict[str, Any] = session.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=True,
            exclude={"lines": {"__all__": {"shown"}}},
        )
        return json.dumps(raw, ensure_ascii=False, indent=2, sort_keys=True)

    @staticmethod
    def to_markdown(session: SessionRecord) -> str:
        parts = [
            f"# {session.title}",
            f"- **Session ID**: `{session.id}`",
            f"- **Started**: {session.startedAt.isoformat()}",
        ]
        if session.endedAt:
            parts.append(f"- **Ended**: {session.endedAt.isoformat()}")
        parts.append(f"- **Primary Pair**: {', '.join(session.primaryLangs)}")
        parts.append("")

        if session.notes:
            n = session.notes
            if n.summary:
                parts.extend(["## Executive Summary", n.summary, ""])
            if n.topics:
                parts.append("## Topics")
                for topic in n.topics:
                    parts.append(f"### {topic.title} (`t={topic.start:.1f}s`)")
                    if topic.summary:
                        parts.append(topic.summary)
                    for pt in topic.points:
                        parts.append(f"- {pt}")
                    if topic.fishbone and topic.fishbone.branches:
                        parts.append(f"- **Fishbone ({topic.fishbone.question})**:")
                        for br in topic.fishbone.branches:
                            parts.append(f"  - *{br.label}*: {br.detail} (support: {br.support})")
                    parts.append("")
            if n.conclusions:
                parts.append("## Conclusions")
                for c in n.conclusions:
                    owner = f" ({c.owner})" if c.owner else ""
                    parts.append(f"- {c.text}{owner}")
                parts.append("")
            if n.todos:
                parts.append("## Action Items / To-Dos")
                for td in n.todos:
                    owner = f" — **{td.owner}**" if td.owner else ""
                    parts.append(f"- [ ] {td.text}{owner}")
                parts.append("")
            if n.terms:
                parts.append("## Glossary & Terms")
                for tm in n.terms:
                    heard_str = f" *(heard as: {', '.join(tm.heard)})*" if tm.heard else ""
                    reading_str = f" [{tm.reading}]" if tm.reading else ""
                    trans_str = f" → {tm.translation}" if tm.translation else ""
                    parts.append(f"- **{tm.name}**{reading_str}{trans_str}: {tm.note}{heard_str}")
                parts.append("")

        parts.append("## Bilingual Transcript")
        for line in session.lines:
            speaker_tag = "Me" if line.speaker == "me" else session.voiceNames.get(str(line.voice or ""), line.speaker.capitalize())
            parts.append(f"**[{line.t:.1f}s] {speaker_tag} ({line.srcLang})**: {line.shown}")
            if line.jaMeta and line.jaMeta.romaji:
                parts.append(f"  - *Romaji*: {line.jaMeta.romaji}")
            if line.dst:
                parts.append(f"  - **({line.dstLang})**: {line.dst}")
            parts.append("")

        return "\n".join(parts)

    @staticmethod
    def to_srt(session: SessionRecord, bilingual: bool = True) -> str:
        blocks = []
        lines = session.lines
        for idx, line in enumerate(lines, start=1):
            start_s = line.t
            next_s = lines[idx].t if idx < len(lines) and lines[idx].t > start_s else start_s + 3.5
            end_s = min(next_s, start_s + 6.0)
            text_rows = []
            if bilingual:
                text_rows.append(line.shown)
            if line.dst:
                text_rows.append(line.dst)
            elif not bilingual:
                text_rows.append(line.shown)
            blocks.append(
                f"{idx}\n{_format_srt_timestamp(start_s)} --> {_format_srt_timestamp(end_s)}\n"
                + "\n".join(text_rows)
            )
        return "\n\n".join(blocks) + ("\n" if blocks else "")

    @staticmethod
    def to_vtt(session: SessionRecord, bilingual: bool = True) -> str:
        blocks = ["WEBVTT", ""]
        lines = session.lines
        for idx, line in enumerate(lines):
            start_s = line.t
            next_s = (
                lines[idx + 1].t
                if idx + 1 < len(lines) and lines[idx + 1].t > start_s
                else start_s + 3.5
            )
            end_s = min(next_s, start_s + 6.0)
            text_rows = [line.shown] if bilingual else []
            if line.dst:
                text_rows.append(line.dst)
            elif not text_rows:
                text_rows.append(line.shown)
            blocks.append(
                f"{_format_vtt_timestamp(start_s)} --> {_format_vtt_timestamp(end_s)}\n"
                + "\n".join(text_rows)
                + "\n"
            )
        return "\n".join(blocks)
