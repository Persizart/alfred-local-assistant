from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import HistoryResponse
from api.security import require_api_key


router = APIRouter(
    prefix="/history",
    tags=["histórico"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=HistoryResponse)
async def history(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    category: Literal["all", "conversation", "memory", "tasks", "audit"] = Query(
        default="all"
    ),
    limit: int = Query(default=200, ge=1, le=1000),
) -> HistoryResponse:
    items = await service.history(category=category, limit=limit)
    return HistoryResponse(
        items=items,
        count=len(items),
        category=category,
        request_id=request_id,
    )
