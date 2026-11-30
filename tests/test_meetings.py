from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_zoom_style_meeting_room_creation_signaling_and_multilingual_fanout() -> None:
    with TestClient(app) as client:
        # 1. Host creates a shareable meeting room
        create_res = client.post(
            "/api/v1/meetings",
            json={
                "title": "Tokyo <-> London Launch Call",
                "hostName": "Alice",
                "defaultSpeakingLang": "en",
                "defaultListeningLang": "ja",
            },
        )
        assert create_res.status_code == 201
        room = create_res.json()
        room_code = room["roomCode"]
        assert len(room_code) == 12  # xxx-xxxx-xxx format

        # 2. Anyone with the link can look up room metadata
        get_res = client.get(f"/api/v1/meetings/{room_code}")
        assert get_res.status_code == 200
        assert get_res.json()["title"] == "Tokyo <-> London Launch Call"

        # 3. Two participants join with opposite Speaking & Hearing languages:
        #    - Alice: speaks 'en', wants to hear 'ja'
        #    - Kenji: speaks 'ja', wants to hear 'en'
        ws_alice_url = (
            f"/ws/meetings/{room_code}?participantId=p_alice&name=Alice"
            "&speakingLang=en&listeningLang=ja&autoTts=false"
        )
        ws_kenji_url = (
            f"/ws/meetings/{room_code}?participantId=p_kenji&name=Kenji"
            "&speakingLang=ja&listeningLang=en&autoTts=false"
        )

        with client.websocket_connect(ws_alice_url) as ws_alice:
            joined_a = ws_alice.receive_json()
            assert joined_a["type"] == "room_joined"
            assert len(joined_a["participants"]) == 1

            with client.websocket_connect(ws_kenji_url) as ws_kenji:
                joined_k = ws_kenji.receive_json()
                assert joined_k["type"] == "room_joined"
                assert len(joined_k["participants"]) == 2

                # Alice receives notification that Kenji joined
                notif_a = ws_alice.receive_json()
                assert notif_a["type"] == "participant_joined"
                assert notif_a["participant"]["displayName"] == "Kenji"

                # 4. WebRTC Offer/Answer signaling relay between Alice and Kenji
                ws_alice.send_json(
                    {
                        "type": "webrtc_offer",
                        "targetId": "p_kenji",
                        "sdp": {"type": "offer", "sdp": "v=0..."},
                    }
                )
                offer_at_kenji = ws_kenji.receive_json()
                assert offer_at_kenji["type"] == "webrtc_offer"
                assert offer_at_kenji["fromId"] == "p_alice"

                # 5. Kenji speaks Japanese -> Alice hears/reads Japanese or her listeningLang,
                #    and Kenji's utterance is translated into English when Alice switches to 'en'!
                ws_alice.send_json(
                    {
                        "type": "update_preferences",
                        "speakingLang": "en",
                        "listeningLang": "en",
                    }
                )
                # Both receive participant_updated
                assert ws_alice.receive_json()["type"] == "participant_updated"
                assert ws_kenji.receive_json()["type"] == "participant_updated"

                # Alice speaks English -> Kenji (listeningLang='en') and let's switch Kenji to listeningLang='ja'!
                ws_kenji.send_json(
                    {
                        "type": "update_preferences",
                        "speakingLang": "ja",
                        "listeningLang": "ja",
                    }
                )
                assert ws_alice.receive_json()["type"] == "participant_updated"
                assert ws_kenji.receive_json()["type"] == "participant_updated"

                # Now Alice speaks English while Kenji wants to hear Japanese ('ja')!
                ws_alice.send_json(
                    {
                        "type": "speech_text",
                        "text": "Welcome Kenji! Can everyone see my screen clearly?",
                    }
                )
                utt_alice = ws_alice.receive_json()
                utt_kenji = ws_kenji.receive_json()

                assert utt_alice["type"] == "meeting_utterance"
                assert utt_kenji["type"] == "meeting_utterance"
                assert utt_kenji["targetLang"] == "ja"
                assert len(utt_kenji["translatedText"]) > 0
                # Alice has listeningLang='en', so she gets English
                assert utt_alice["targetLang"] == "en"
