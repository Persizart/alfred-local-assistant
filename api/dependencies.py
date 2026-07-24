from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from api.events import EventBus
from api.security import require_api_key
from api.service import AlfredAPIService


Authenticated = Annotated[str, Depends(require_api_key)]


def get_service(request: Request) -> AlfredAPIService:
    return request.app.state.service


def get_event_bus(request: Request) -> EventBus:
    return request.app.state.event_bus


def get_request_id(request: Request) -> str:
    return request.state.request_id


ServiceDependency = Annotated[AlfredAPIService, Depends(get_service)]
RequestIDDependency = Annotated[str, Depends(get_request_id)]
