from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, Dict, Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)


class SessionConnectionManager:
    """
    Real-time pub/sub room manager for live bilingual subtitles, simultaneous interpreting,
    live ASR fixes, and background AI meeting notes updates.
    """

    def __init__(self) -> None:
        self._rooms: Dict[str, Set[WebSocket]] = defaultdict(set)
        self._notes_locks: Dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def connect(self, session_id: str, websocket: WebSocket) -> None:
        await websocket.accept()
        self._rooms[session_id].add(websocket)

    def disconnect(self, session_id: str, websocket: WebSocket) -> None:
        conns = self._rooms.get(session_id)
        if conns:
            conns.discard(websocket)
            if not conns:
                self._rooms.pop(session_id, None)

    def subscriber_count(self, session_id: str) -> int:
        return len(self._rooms.get(session_id, set()))

    async def broadcast(self, session_id: str, event: Dict[str, Any]) -> None:
        conns = list(self._rooms.get(session_id, set()))
        stale: list[WebSocket] = []
        for ws in conns:
            try:
                await ws.send_json(event)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(session_id, ws)

    def get_notes_lock(self, session_id: str) -> asyncio.Lock:
        return self._notes_locks[session_id]


ws_manager = SessionConnectionManager()
