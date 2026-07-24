from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import RequestIDDependency, ServiceDependency
from api.security import require_api_key
from api.models import ChatRequest, ChatResponse


router = APIRouter(
    prefix="/chat",
    tags=["chat"],
    dependencies=[Depends(require_api_key)],
)


@router.post("", response_model=ChatResponse)
async def chat(
    body: ChatRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> ChatResponse:
    response = await service.ask(body.message, request_id=request_id)
    return ChatResponse(
        response=response,
        request_id=request_id,
    )
