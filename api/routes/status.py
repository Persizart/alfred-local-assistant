from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import RuntimeStatusResponse
from api.security import require_api_key


router = APIRouter(
    prefix="/status",
    tags=["status"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=RuntimeStatusResponse)
async def runtime_status(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> RuntimeStatusResponse:
    data = await service.runtime_status()
    return RuntimeStatusResponse(**data, request_id=request_id)
