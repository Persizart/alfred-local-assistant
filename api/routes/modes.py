from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import (
    RequestIDDependency,
    ServiceDependency,
)
from api.models import (
    ModePreferenceRequest,
    ModeStatusResponse,
    PrivacyCheckRequest,
    PrivacyDecisionResponse,
)
from api.security import require_api_key


router = APIRouter(
    prefix="/modes",
    tags=["modos"],
    dependencies=[Depends(require_api_key)],
)


@router.get(
    "/status",
    response_model=ModeStatusResponse,
)
async def mode_status(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    force_check: bool = Query(default=False),
) -> ModeStatusResponse:
    data = await service.mode_status(
        force_check=force_check,
        request_id=request_id,
    )
    return ModeStatusResponse(
        **data,
        request_id=request_id,
    )


@router.put(
    "/preference",
    response_model=ModeStatusResponse,
)
async def set_mode_preference(
    body: ModePreferenceRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> ModeStatusResponse:
    data = await service.set_operation_mode(
        body.preference,
        request_id=request_id,
    )
    return ModeStatusResponse(
        **data,
        request_id=request_id,
    )


@router.post(
    "/privacy/check",
    response_model=PrivacyDecisionResponse,
)
async def privacy_check(
    body: PrivacyCheckRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> PrivacyDecisionResponse:
    data = await service.privacy_check(
        body.text,
        online_action=body.online_action,
        confirmed_online=body.confirmed_online,
        contains_file_content=body.contains_file_content,
        contains_memory=body.contains_memory,
        contains_personal_data=body.contains_personal_data,
        force_connectivity_check=(
            body.force_connectivity_check
        ),
        request_id=request_id,
    )
    return PrivacyDecisionResponse(
        **data,
        request_id=request_id,
    )
