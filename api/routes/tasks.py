from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import RequestIDDependency, ServiceDependency
from api.security import require_api_key
from api.models import (
    OperationResponse,
    TaskApproveRequest,
    TaskCreateRequest,
    TaskExecuteRequest,
    TaskListResponse,
    TaskReasonRequest,
    TaskResponse,
)


router = APIRouter(
    prefix="/tasks",
    tags=["tarefas"],
    dependencies=[Depends(require_api_key)],
)


@router.get("", response_model=TaskListResponse)
async def list_tasks(
    service: ServiceDependency,
    request_id: RequestIDDependency,
    status: list[str] | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> TaskListResponse:
    statuses = tuple(status) if status else None
    tasks = await service.list_tasks(
        statuses=statuses,
        limit=limit,
        offset=offset,
    )
    return TaskListResponse(
        tasks=tasks,
        count=len(tasks),
        limit=limit,
        offset=offset,
        request_id=request_id,
    )


@router.post("", response_model=TaskResponse, status_code=201)
async def create_task(
    body: TaskCreateRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> TaskResponse:
    task = await service.create_task(
        body.user_request,
        context=body.context,
        request_id=request_id,
    )
    return TaskResponse(task=task, request_id=request_id)


@router.get("/{task_id}", response_model=TaskResponse)
async def get_task(
    task_id: str,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> TaskResponse:
    task = await service.get_task(task_id)
    return TaskResponse(task=task, request_id=request_id)


@router.post("/{task_id}/execute", response_model=OperationResponse)
async def execute_task(
    task_id: str,
    body: TaskExecuteRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.execute_task(
        task_id,
        until_blocked=body.until_blocked,
        max_steps=body.max_steps,
        request_id=request_id,
    )
    return OperationResponse(
        message="Execução da tarefa processada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/approve", response_model=OperationResponse)
async def approve_task(
    task_id: str,
    body: TaskApproveRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.approve_task(
        task_id,
        approved_by=body.approved_by,
        ttl_seconds=body.ttl_seconds,
        request_id=request_id,
    )
    return OperationResponse(
        message="Permissão da tarefa aprovada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/deny", response_model=OperationResponse)
async def deny_task(
    task_id: str,
    body: TaskReasonRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.deny_task(
        task_id,
        reason=body.reason,
        request_id=request_id,
    )
    return OperationResponse(
        message="Permissão da tarefa negada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/pause", response_model=OperationResponse)
async def pause_task(
    task_id: str,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.pause_task(task_id, request_id=request_id)
    return OperationResponse(
        message="Tarefa pausada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/resume", response_model=OperationResponse)
async def resume_task(
    task_id: str,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.resume_task(task_id, request_id=request_id)
    return OperationResponse(
        message="Tarefa retomada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/cancel", response_model=OperationResponse)
async def cancel_task(
    task_id: str,
    body: TaskReasonRequest,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.cancel_task(
        task_id,
        reason=body.reason,
        request_id=request_id,
    )
    return OperationResponse(
        message="Tarefa cancelada.",
        request_id=request_id,
        data=result,
    )


@router.post("/{task_id}/recover", response_model=OperationResponse)
async def recover_task(
    task_id: str,
    service: ServiceDependency,
    request_id: RequestIDDependency,
) -> OperationResponse:
    result = await service.recover_task(task_id, request_id=request_id)
    return OperationResponse(
        message="Recuperação da tarefa processada.",
        request_id=request_id,
        data=result,
    )
