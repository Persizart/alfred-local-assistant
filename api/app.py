from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import settings as alfred_settings
from api.config import (
    API_PREFIX,
    API_VERSION,
    APISettings,
    load_api_settings,
    load_or_create_api_key,
)
from api.errors import install_exception_handlers
from api.events import EventBus
from api.middleware import RequestContextMiddleware, RequestPolicyMiddleware
from api.models import RootResponse
from api.routes import router as api_router
from api.service import AlfredAPIService


logger = logging.getLogger("alfred.api")


def create_app(api_settings: APISettings | None = None) -> FastAPI:
    resolved = api_settings or load_api_settings()
    api_key = load_or_create_api_key(resolved)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        event_bus = EventBus(
            queue_size=resolved.websocket_queue_size,
            heartbeat_seconds=resolved.websocket_heartbeat_seconds,
        )
        await event_bus.start()

        service = await asyncio.to_thread(
            AlfredAPIService,
            alfred_settings,
            event_bus,
        )

        application.state.api_settings = resolved
        application.state.api_key = api_key
        application.state.event_bus = event_bus
        application.state.service = service

        await event_bus.publish(
            "api.started",
            data={
                "app_name": alfred_settings.app_name,
                "api_version": API_VERSION,
            },
        )

        try:
            yield
        finally:
            await event_bus.publish("api.stopping", data={})
            await service.close()
            await event_bus.close()

    docs_url = "/docs" if resolved.docs_enabled else None
    redoc_url = "/redoc" if resolved.docs_enabled else None
    openapi_url = "/openapi.json" if resolved.docs_enabled else None

    application = FastAPI(
        title=f"{alfred_settings.app_name} Local API",
        summary="API local, autenticada e orientada a eventos do Alfred.",
        description=(
            "Comunicação local com chat, memória, provedores de LLM, "
            "tarefas persistidas e eventos em tempo real."
        ),
        version=API_VERSION,
        docs_url=docs_url,
        redoc_url=redoc_url,
        openapi_url=openapi_url,
        lifespan=lifespan,
    )

    application.state.api_settings = resolved
    application.state.api_key = api_key

    application.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(resolved.trusted_hosts),
    )
    application.add_middleware(
        RequestPolicyMiddleware,
        requests_per_minute=resolved.requests_per_minute,
        max_request_bytes=resolved.max_request_bytes,
    )
    application.add_middleware(RequestContextMiddleware)

    if resolved.allowed_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=list(resolved.allowed_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "X-Alfred-API-Key"],
        )

    install_exception_handlers(application)
    application.include_router(api_router, prefix=API_PREFIX)

    @application.get("/", response_model=RootResponse, include_in_schema=False)
    async def root() -> RootResponse:
        return RootResponse(
            name=f"{alfred_settings.app_name} Local API",
            api_version=API_VERSION,
            api_prefix=API_PREFIX,
            docs_url=docs_url,
            health_url=f"{API_PREFIX}/health",
        )

    return application


app = create_app()
