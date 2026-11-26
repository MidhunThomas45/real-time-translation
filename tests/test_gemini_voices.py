from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_gemini_multi_voice_catalog_preview_and_session_selection() -> None:
    with TestClient(app) as client:
        # 1. List Japanese & English Gemini voices (featured + live Extended Voice Library)
        v_resp = client.get("/api/v1/voices", params={"language": "ja"})
        assert v_resp.status_code == 200
        v_data = v_resp.json()
        assert v_data["featuredCount"] >= 6
        assert v_data["catalogCount"] >= 1
        featured_ids = {v["id"] for v in v_data["featuredVoices"]}
        assert {"Kore", "Puck", "ja-jp-advisor-2"}.issubset(featured_ids)

        # 2. Live preview with a native Japanese catalog voice ('ja-jp-advisor-2')
        prev_resp = client.post(
            "/api/v1/voices/preview",
            json={
                "voice": "ja-jp-advisor-2",
                "language": "ja",
                "text": "こんにちは。新しい音声のテストです。",
                "style": "polite and calm",
            },
        )
        assert prev_resp.status_code == 200
        prev = prev_resp.json()
        assert prev["provider"] == "gemini-tts"
        assert prev["voice"] == "ja-jp-advisor-2"
        assert prev["mimeType"] == "audio/wav"
        assert prev["byteLength"] > 10000

        # 3. Create session pinned to 'Puck' voice, switch to 'Charon' via PATCH/WS, and speak
        ses = client.post(
            "/api/v1/sessions",
            json={
                "title": "Voice Selection Test",
                "targetLang": "ja",
                "ttsVoice": "Puck",
                "ttsStyle": "friendly and clear",
            },
        )
        assert ses.status_code == 201
        session_id = ses.json()["id"]
        assert ses.json()["ttsVoice"] == "Puck"

        # Hold-to-talk inherits session's 'Puck' voice when `voice` is omitted
        speak1 = client.post(
            "/api/v1/translate/speak",
            json={
                "text": "Good afternoon everyone, welcome to the demo.",
                "sourceLang": "en",
                "targetLang": "ja",
                "sessionId": session_id,
                "synthesizeAudio": True,
            },
        )
        assert speak1.status_code == 200
        sp1 = speak1.json()
        assert sp1["tts"]["provider"] == "gemini-tts"
        assert sp1["tts"]["voice"] == "Puck"
        assert sp1["tts"]["byteLength"] > 10000

        # Override voice per-call to 'Aoede' for JA -> EN interpreting
        speak2 = client.post(
            "/api/v1/translate/speak",
            json={
                "text": "ご質問があればいつでもお知らせください。",
                "sourceLang": "ja",
                "targetLang": "en",
                "sessionId": session_id,
                "voice": "Aoede",
                "voiceStyle": "warm and welcoming",
                "synthesizeAudio": True,
            },
        )
        assert speak2.status_code == 200
        sp2 = speak2.json()
        assert sp2["tts"]["provider"] == "gemini-tts"
        assert sp2["tts"]["voice"] == "Aoede"
        assert sp2["tts"]["byteLength"] > 10000

        # Switch session voice live over WebSocket `config` frame
        with client.websocket_connect(f"/ws/sessions/{session_id}") as ws:
            joined = ws.receive_json()
            assert joined["ttsVoice"] == "Puck"

            ws.send_json({"type": "config", "ttsVoice": "Charon", "ttsStyle": "executive calm"})
            upd = ws.receive_json()
            assert upd["type"] == "session_updated"
            assert upd["ttsVoice"] == "Charon"

        client.delete(f"/api/v1/sessions/{session_id}")
