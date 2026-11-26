from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_end_to_end_rest_and_websocket_pipeline() -> None:
    with TestClient(app) as client:
        # 1. Health & AI Check (verifies local MongoDB + live Gemini API)
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["database"]["ok"] is True
        assert h_json["primaryLanguages"] == ["ja", "en"]

        ai_check = client.get("/api/v1/health/ai-check")
        assert ai_check.status_code == 200
        ai_json = ai_check.json()
        assert ai_json["ok"] is True
        assert ai_json["gemini"]["ok"] is True

        # 2. Languages catalog
        langs = client.get("/api/v1/languages")
        assert langs.status_code == 200
        assert langs.json()["count"] >= 16

        # 3. Direct EN -> JA translation (with Romaji & Furigana) + JA -> EN auto-flip
        en_to_ja = client.post(
            "/api/v1/translate",
            json={
                "text": "Good morning! Let's review the Tokyo deployment schedule today.",
                "sourceLang": "auto",
                "targetLang": "ja",
                "japaneseOptions": {
                    "register_style": "keigo",
                    "include_romaji": True,
                    "include_furigana": True,
                    "auto_bidirectional_ja_en": True,
                },
            },
        )
        assert en_to_ja.status_code == 200
        r1 = en_to_ja.json()
        assert r1["detectedSourceLang"] == "en"
        assert r1["targetLang"] == "ja"
        assert len(r1["translatedText"]) > 0
        assert r1["jaMeta"] is not None

        ja_to_en = client.post(
            "/api/v1/translate",
            json={
                "text": "来週の金曜日に本番環境へリリースする予定です。",
                "sourceLang": "auto",
                "targetLang": "ja",  # Auto-flips to 'en' because input is already Japanese!
            },
        )
        assert ja_to_en.status_code == 200
        r2 = ja_to_en.json()
        assert r2["detectedSourceLang"] == "ja"
        assert r2["targetLang"] == "en"
        assert len(r2["translatedText"]) > 0

        # 4. Multilingual support (Spanish -> Japanese)
        es_to_ja = client.post(
            "/api/v1/translate",
            json={
                "text": "Necesitamos confirmar el presupuesto del proyecto mañana.",
                "sourceLang": "es",
                "targetLang": "ja",
            },
        )
        assert es_to_ja.status_code == 200
        assert es_to_ja.json()["targetLang"] == "ja"

        # 5. Create Glossary + Bilingual Session + Utterances + Batch Fix + Undo + Search
        gls = client.post(
            "/api/v1/glossary",
            json={
                "term": "CicadaCloud",
                "sourceLang": "ja",
                "targetLang": "en",
                "translation": "CicadaCloud",
                "reading": "シケーダクラウド",
                "heard": ["シケダクラウド", "シカダクラウド"],
                "note": "Internal real-time translation platform",
            },
        )
        assert gls.status_code == 201
        gls_id = gls.json()["id"]

        ses_resp = client.post(
            "/api/v1/sessions",
            json={
                "title": "JA-EN Architecture Sync",
                "sourceLang": "auto",
                "targetLang": "en",
                "notesLang": "en",
            },
        )
        assert ses_resp.status_code == 201
        session_id = ses_resp.json()["id"]

        # Add Japanese utterance containing ASR mishearing ("シカダクラウド") -> auto-fixed to CicadaCloud!
        line1 = client.post(
            f"/api/v1/sessions/{session_id}/lines",
            json={
                "text": "田中です。シカダクラウドのレイテンシを200ミリ秒以下に改善しました。",
                "speaker": "them",
                "voice": 1,
            },
        )
        assert line1.status_code == 201
        l1_data = line1.json()
        assert "CicadaCloud" in l1_data["shown"]
        assert l1_data["dstLang"] == "en"

        # Hold-to-talk simultaneous interpreting ("me" speaking English -> Japanese + TTS audio)
        speak = client.post(
            "/api/v1/translate/speak",
            json={
                "text": "Thank you Tanaka-san, please share the benchmark report by Thursday.",
                "sourceLang": "en",
                "targetLang": "ja",
                "sessionId": session_id,
                "synthesizeAudio": True,
            },
        )
        assert speak.status_code == 200
        sp_json = speak.json()
        assert sp_json["line"]["speaker"] == "me"
        assert sp_json["line"]["id"].startswith("m")
        assert sp_json["tts"]["byteLength"] > 0

        # Apply live correction + undo
        fix_resp = client.post(
            f"/api/v1/sessions/{session_id}/fixes",
            json={
                "lineId": l1_data["id"],
                "from": "200ミリ秒",
                "to": "150ミリ秒",
                "action": "apply",
                "retranslate": False,
            },
        )
        assert fix_resp.status_code == 200
        assert fix_resp.json()["modifiedCount"] == 1
        assert "150ミリ秒" in fix_resp.json()["lines"][0]["shown"]

        undo_resp = client.post(f"/api/v1/sessions/{session_id}/fixes/undo")
        assert undo_resp.status_code == 200
        assert "200ミリ秒" in undo_resp.json()["lines"][0]["shown"]

        # Homophone & Kana-normalized TranscriptSearch (search Katakana variant -> matches CicadaCloud line!)
        search_resp = client.get(
            f"/api/v1/sessions/{session_id}/search", params={"q": "シケダクラウド"}
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["count"] >= 1

        # 6. Real-Time WebSocket Session Stream
        with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
            joined = ws.receive_json()
            assert joined["type"] == "session_joined"

            ws.send_json({"type": "partial_text", "text": "次のステップについて"})
            partial_ev = ws.receive_json()
            assert partial_ev["type"] == "partial_subtitle"
            assert len(partial_ev["translatedText"]) > 0

            ws.send_json(
                {
                    "type": "final_text",
                    "text": "木曜日の午前中にセキュリティ監査を実施しましょう。",
                    "speaker": "them",
                }
            )
            added_ev = ws.receive_json()
            assert added_ev["type"] == "line_added"
            assert added_ev["line"]["dstLang"] == "en"

        # 7. Generate Structured AI Meeting Notes (Topics, Fishbone, Conclusions, Todos, Terms)
        notes_resp = client.post(
            f"/api/v1/sessions/{session_id}/notes",
            json={"language": "en", "final": True},
        )
        assert notes_resp.status_code == 200
        notes_data = notes_resp.json()
        assert len(notes_data["summary"]) > 0
        assert notes_data["covered"] >= 3

        # 8. Export in Cicada JSON, Markdown, and Bilingual SRT
        for fmt in ("cicada", "markdown", "srt", "vtt"):
            exp = client.get(f"/api/v1/sessions/{session_id}/export", params={"format": fmt})
            assert exp.status_code == 200
            assert len(exp.text) > 20

        # 9. Password-Protected Share Link & Revocation
        share_create = client.post(
            f"/api/v1/sessions/{session_id}/shares",
            json={"scope": "full", "days": 7, "password": "tokyo2026"},
        )
        assert share_create.status_code == 201
        sh = share_create.json()
        share_id = sh["id"]
        manage_token = sh["manageToken"]

        locked_read = client.get(f"/api/v1/shares/{share_id}")
        assert locked_read.status_code == 200
        assert locked_read.json()["status"] == "password_required"

        unlocked = client.post(
            f"/api/v1/shares/{share_id}/unlock", json={"password": "tokyo2026"}
        )
        assert unlocked.status_code == 200
        assert unlocked.json()["status"] == "ok"
        assert len(unlocked.json()["record"]["lines"]) >= 3

        revoked = client.delete(
            f"/api/v1/shares/{share_id}", headers={"X-Manage-Token": manage_token}
        )
        assert revoked.status_code == 200

        # Cleanup created test glossary & session
        client.delete(f"/api/v1/glossary/{gls_id}")
        client.delete(f"/api/v1/sessions/{session_id}")
