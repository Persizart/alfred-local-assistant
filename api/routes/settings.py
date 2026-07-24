from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import RuntimeSettingsRequest, RuntimeSettingsResponse
from api.security import require_api_key


router = APIRouter(
    prefix="/settings",
    tags=["configurações"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=RuntimeSettingsResponse)
async def get_settings(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> RuntimeSettingsResponse:
    data = await service.runtime_settings()
    return RuntimeSettingsResponse(**data, request_id=request_id)


@router.put("", response_model=RuntimeSettingsResponse)
async def update_settings(
    body: RuntimeSettingsRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> RuntimeSettingsResponse:
    data = await service.update_runtime_settings(
        mode_preference=body.mode_preference,
        provider_order=body.provider_order,
        request_id=request_id,
    )
    return RuntimeSettingsResponse(**data, request_id=request_id)
