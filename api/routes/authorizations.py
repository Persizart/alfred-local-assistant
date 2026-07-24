from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import (
    AuthorizationDecisionRequest,
    AuthorizationListResponse,
    OperationResponse,
)
from api.security import require_api_key


router = APIRouter(
    prefix="/authorizations",
    tags=["autorizações"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=AuthorizationListResponse)
async def list_authorizations(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    include_resolved: bool = Query(default=False),
) -> AuthorizationListResponse:
    items = await service.list_authorizations(include_resolved=include_resolved)
    return AuthorizationListResponse(
        authorizations=items,
        count=len(items),
        request_id=request_id,
    )


@router.post("/{authorization_id}/approve", response_model=OperationResponse)
async def approve_authorization(
    authorization_id: str,
    body: AuthorizationDecisionRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.approve_authorization(
        authorization_id,
        approved_by=body.approved_by,
        ttl_seconds=body.ttl_seconds,
        request_id=request_id,
    )
    return OperationResponse(
        message="Autorização aprovada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{authorization_id}/deny", response_model=OperationResponse)
async def deny_authorization(
    authorization_id: str,
    body: AuthorizationDecisionRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.deny_authorization(
        authorization_id,
        reason=body.reason or "Negada pelo usuário no Alfred Desktop.",
        request_id=request_id,
    )
    return OperationResponse(
        message="Autorização negada.",
        request_id=request_id,
        data=result,
    )
