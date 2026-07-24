from __future__ import annotations

from fastapi import APIRouter

from api.routes import (
    authorizations,
    chat,
    health,
    history,
    memory,
    modes,
    settings,
    status,
    processes,
    providers,
    tasks,
    websocket,
)


router = APIRouter()
router.include_router(health.router)
router.include_router(status.router)
router.include_router(chat.router)
router.include_router(memory.router)
router.include_router(history.router)
router.include_router(modes.router)
router.include_router(providers.router)
router.include_router(settings.router)
router.include_router(tasks.router)
router.include_router(authorizations.router)
router.include_router(processes.router)
router.include_router(websocket.router)


__all__ = ["router"]
