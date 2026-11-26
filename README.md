# Cicada Real-Time Multilingual Translation Backend (JA ↔ EN Primary Focus)

A production-ready **Python FastAPI + MongoDB + Google Gemini** backend inspired by [wquguru/cicada](https://github.com/wquguru/cicada), purpose-built for **real-time bilingual subtitles, simultaneous interpreting, live ASR term corrections, and structured AI meeting notes** across **16 languages** with specialized **Japanese (`ja`) ↔ English (`en`)** linguistic intelligence.

---

## Key Capabilities (Cicada Architecture + JA/EN Specialization)

1. **Two-Tier Real-Time Translation (`partial` vs. `final`)**
   - **Interim Subtitle Partials (`partial=True`)**: Ultra-low-latency streaming translations (`thinking_budget=0` + LRU cache) for live subtitle bars.
   - **Context-Aware Final Utterances (`partial=False`)**: Uses recent session dialogue context to resolve omitted Japanese subjects (*zero anaphora* / 主語省略), enforces custom glossaries, and attaches **Hepburn Romaji**, **Kanji Furigana** (`会議[かいぎ]`), and **speech politeness/register** (`polite` です/ます, `keigo` ビジネス敬語, `casual`, `literal`).
   - **Automatic Bidirectional JA ↔ EN Flip**: When listening with target `ja`, English speech translates to Japanese and Japanese speech automatically translates to English (while Spanish/Chinese/Korean/etc. translate into your target language).

2. **Multimodal Audio ASR + Gemini Multi-Voice Interpreting (`SpeakEngine`)**
   - Upload or stream `WAV`, `PCM16`, `WebM`, `MP3`, or `Ogg` audio chunks for single-pass Gemini language detection, speech transcription, ASR fix detection, and translation.
   - **Gemini 3.8 Native Multi-Voice Selection (`/api/v1/voices` & `/api/v1/translate/speak`)**: Choose from Gemini prebuilt multilingual voices (`Kore`, `Puck`, `Aoede`, `Charon`, `Zephyr`, `Fenrir`, `Leda`, `Orus`), native Japanese/English Extended Voice Library speakers (`ja-jp-advisor-2`, `ja-jp-advisor-1`, `en-us-advisor-1`), or create custom persistent personas via **Gemini Voice Design** (`POST /api/v1/voices/design`), with automatic `speech_metadata` vocal style alignment (`polite`, `keigo`, `casual`).

3. **Live ASR Corrections, Batch Fixes, Glossary & Full Undo**
   - Preserves raw heard `src` while computing `shown` via `LineFix` rules (`ask`, `off`, `user`), matching Cicada's `Correction` model.
   - Supports single-line or session-wide batch replacements (`applyAll=True`), automatic learning into MongoDB `glossaries`, and full multi-step undo (`/fixes/undo`).

4. **Japanese Kana/Romaji & Homophone Transcript Search**
   - Normalizes Katakana ↔ Hiragana, full-width ↔ half-width (`NFKC`), Romaji, Furigana, and Glossary `heard` mishearings so searching a phonetic variant finds the exact timestamped transcript lines.

5. **Structured AI Meeting Notes & Exports**
   - Generates incremental live notes (`final=False`) and comprehensive post-meeting notes (`final=True`) with **Executive Summary**, **Timestamped Topics**, **Fishbone Diagrams**, **Conclusions**, **Action Items/To-Dos**, **Glossary Terms**, and **Speaker Voice Guesses**.
   - Exports in **Cicada Native `session.json`**, **Markdown**, **Bilingual SRT**, and **WebVTT**, plus **PBKDF2 password-protected expiring Share Links**.

---

## Quick Start

### 1. Prerequisites
- Python 3.11+
- Local MongoDB running on `mongodb://localhost:27017`

### 2. Install & Run
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

- **Interactive Swagger UI**: http://localhost:8000/docs
- **Health & Live Gemini Check**: http://localhost:8000/api/v1/health/ai-check

---

## REST & WebSocket API Reference

| Method & Path | Description |
|---|---|
| `GET /api/v1/health` | Service & local MongoDB health check |
| `GET /api/v1/health/ai-check` | Live Gemini model & MongoDB verification (`AICheck`) |
| `GET /api/v1/languages` | Supported 16 languages, registers, and default Gemini voices |
| `GET /api/v1/voices` | List featured & Extended Voice Library Gemini voices (`?language=ja&gender=female`) |
| `POST /api/v1/voices/preview` | Synthesize live `audio/wav` preview for any Gemini voice & style |
| `POST /api/v1/voices/design` | Create a persistent custom Gemini Voice Design persona (`voice_...`) |
| `DELETE /api/v1/voices/{voice_id}` | Delete a stored custom designed voice |
| `POST /api/v1/translate` | Instant partial or context-aware final text translation |
| `POST /api/v1/translate/stream` | Server-Sent Events (SSE) token-by-token translation stream |
| `POST /api/v1/translate/batch` | Batch multi-utterance translation |
| `POST /api/v1/translate/audio` | Multimodal audio ASR + language detection + translation |
| `POST /api/v1/translate/speak` | Hold-to-talk simultaneous interpreting + neural TTS synthesis |
| `POST /api/v1/sessions` | Create a new bilingual meeting/stream session |
| `GET /api/v1/sessions` | List saved sessions in MongoDB |
| `POST /api/v1/sessions/import` | Import a Cicada Mac/Windows `session.json` record |
| `GET /api/v1/sessions/{id}` | Retrieve full bilingual session record |
| `PATCH /api/v1/sessions/{id}` | Rename session or update target language / Japanese register |
| `POST /api/v1/sessions/{id}/lines` | Append utterance with context-aware translation & live WS broadcast |
| `POST /api/v1/sessions/{id}/audio` | Transcribe & translate audio directly into session |
| `POST /api/v1/sessions/{id}/fixes` | Apply, confirm, reject, or batch-apply ASR fixes |
| `POST /api/v1/sessions/{id}/fixes/undo` | Undo last correction snapshot |
| `GET /api/v1/sessions/{id}/search?q=...` | Kana/Romaji/homophone-aware transcript search |
| `POST /api/v1/sessions/{id}/notes` | Generate live or final AI meeting notes + fishbone diagrams |
| `GET /api/v1/sessions/{id}/export` | Export as `cicada`, `markdown`, `srt`, or `vtt` |
| `POST /api/v1/glossary` | Add global or session-scoped JA/EN vocabulary & ASR variants |
| `POST /api/v1/sessions/{id}/shares` | Create expiring (`7`/`30`/`365`d) password-protected share link |
| `WS /ws/translate` | Stateless low-latency text & audio translation WebSocket |
| `WS /ws/sessions/{id}` | Full-duplex live session subtitles, interpreting, fixes & notes WS |
