from __future__ import annotations

from fastapi import APIRouter

from api.config import API_VERSION
from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import HealthResponse, ReadyResponse


router = APIRouter(tags=["saúde"])


@router.get("/health", response_model=HealthResponse)
async def health(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> HealthResponse:
    data = service.health()
    return HealthResponse(
        status=data["status"],
        app_name=data["app_name"],
        api_version=API_VERSION,
        model=data["model"],
        started_at=data["started_at"],
        uptime_seconds=data["uptime_seconds"],
        request_id=request_id,
    )


@router.get("/ready", response_model=ReadyResponse)
async def ready(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> ReadyResponse:
    return ReadyResponse(
        ready=service.ready,
        request_id=request_id,
    )
