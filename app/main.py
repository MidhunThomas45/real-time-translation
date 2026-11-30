from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import admin, auth, glossary, health, meetings, sessions, shares, translate, voices, ws
from app.core.config import get_settings
from app.core.database import db_manager


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    await db_manager.connect()
    try:
        yield
    finally:
        await db_manager.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description=(
            "Cicada-inspired Real-Time Multilingual Translation & Simultaneous Interpreting Backend "
            "powered by FastAPI, MongoDB, and Google Gemini — with specialized Japanese (日本語) <-> English "
            "linguistics, bidirectional auto-flip, live subtitles, hold-to-talk interpreting, ASR fixes with undo, "
            "Kana/homophone transcript search, structured AI meeting notes (with fishbone diagrams), and share links."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router, prefix="/api/v1")
    app.include_router(auth.router, prefix="/api/v1")
    app.include_router(admin.router, prefix="/api/v1")
    app.include_router(voices.router, prefix="/api/v1")
    app.include_router(translate.router, prefix="/api/v1")
    app.include_router(sessions.router, prefix="/api/v1")
    app.include_router(glossary.router, prefix="/api/v1")
    app.include_router(shares.router, prefix="/api/v1")
    app.include_router(meetings.router)
    app.include_router(ws.router)

    @app.get("/", tags=["Root"])
    async def root() -> dict:
        return {
            "name": settings.app_name,
            "version": "1.0.0",
            "primaryFocus": ["ja", "en"],
            "docs": "/docs",
            "health": "/api/v1/health",
            "aiCheck": "/api/v1/health/ai-check",
            "websockets": {
                "statelessTranslate": "/ws/translate",
                "liveSession": "/ws/sessions/{session_id}",
            },
        }

    return app


app = create_app()
