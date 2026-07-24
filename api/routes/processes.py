from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.models import (
    ProcessAuthorizationResponse,
    ProcessInformationResponse,
    ProcessListResponse,
    ProcessMonitorRequest,
    ProcessMonitorResponse,
    ProcessStatusResponse,
    ProcessTerminateRequest,
    ProcessTerminationResponse,
)
from api.security import require_api_key


router = APIRouter(
    prefix="/processes",
    tags=["processos"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/status", response_model=ProcessStatusResponse)
async def process_status(
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> ProcessStatusResponse:
    data = await service.process_status()

    return ProcessStatusResponse(
        **data,
        request_id=request_id,
    )


@router.get("", response_model=ProcessListResponse)
async def list_processes(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    query: str | None = Query(default=None, max_length=200),
    sort_by: Literal[
        "cpu",
        "memory",
        "memory_percent",
        "name",
        "pid",
        "started",
    ] = Query(default="memory"),
    descending: bool = Query(default=True),
    limit: int = Query(default=50, ge=1, le=500),
    sample_seconds: float = Query(default=0.15, ge=0.0, le=2.0),
) -> ProcessListResponse:
    data = await service.list_processes(
        query=query,
        sort_by=sort_by,
        descending=descending,
        limit=limit,
        sample_seconds=sample_seconds,
        request_id=request_id,
    )

    return ProcessListResponse(
        **data,
        request_id=request_id,
    )


@router.get("/{process_id}", response_model=ProcessInformationResponse)
async def process_information(
    process_id: int,
    service: ServiceDependency,
    request_id: RequestIDDependency,
    sample_seconds: float = Query(default=0.15, ge=0.0, le=2.0),
) -> ProcessInformationResponse:
    process = await service.process_information(
        process_id,
        sample_seconds=sample_seconds,
        request_id=request_id,
    )

    return ProcessInformationResponse(
        process=process,
        request_id=request_id,
    )


@router.post(
    "/{process_id}/monitor",
    response_model=ProcessMonitorResponse,
)
async def monitor_process(
    process_id: int,
    body: ProcessMonitorRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> ProcessMonitorResponse:
    data = await service.monitor_process(
        process_id,
        duration_seconds=body.duration_seconds,
        interval_seconds=body.interval_seconds,
        request_id=request_id,
    )

    return ProcessMonitorResponse(
        **data,
        request_id=request_id,
    )


@router.post(
    "/{process_id}/terminate",
    response_model=(
        ProcessAuthorizationResponse
        | ProcessTerminationResponse
    ),
)
async def terminate_process(
    process_id: int,
    body: ProcessTerminateRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> (
    ProcessAuthorizationResponse
    | ProcessTerminationResponse
):
    data = await service.terminate_process(
        process_id,
        confirmed=body.confirmed,
        force=body.force,
        expected_create_time=body.expected_create_time,
        request_id=request_id,
    )

    if data.get("confirmation_required") is True:
        return ProcessAuthorizationResponse(
            **data,
            request_id=request_id,
        )

    return ProcessTerminationResponse(
        **data,
        request_id=request_id,
    )