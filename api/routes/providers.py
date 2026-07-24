from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.security import require_api_key
from api.models import ProviderStatusResponse


router = APIRouter(
    prefix="/providers",
    tags=["LLM"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=ProviderStatusResponse)
async def provider_status(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    force: bool = Query(default=False),
) -> ProviderStatusResponse:
    data = await service.provider_status(force=force)
    return ProviderStatusResponse(
        providers=data["providers"],
        preferred_order=data["preferred_order"],
        health=data["health"],
        last_route=data["last_route"],
        request_id=request_id,
    )
