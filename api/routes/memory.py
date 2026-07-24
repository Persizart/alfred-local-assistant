from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.security import require_api_key
from api.models import MemoryMessagesResponse, OperationResponse


router = APIRouter(
    prefix="/memory",
    tags=["memória"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/messages", response_model=MemoryMessagesResponse)
async def list_messages(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    limit: int = Query(default=50, ge=1, le=500),
) -> MemoryMessagesResponse:
    messages = await service.memory_messages(limit=limit)
    return MemoryMessagesResponse(
        messages=messages,
        count=len(messages),
        limit=limit,
        request_id=request_id,
    )


@router.delete("/messages", response_model=OperationResponse)
async def clear_messages(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    await service.clear_memory(request_id=request_id)
    return OperationResponse(
        message="Histórico da conversa apagado.",
        request_id=request_id,
    )
