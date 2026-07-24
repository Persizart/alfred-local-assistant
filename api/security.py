from __future__ import annotations

import secrets
from typing import Annotated

from fastapi import Request, Security, WebSocket
from fastapi.security import APIKeyHeader

from api.errors import APIError


API_KEY_HEADER_NAME = "X-Alfred-API-Key"
api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
    description="Chave local do Alfred armazenada em data/api_key.txt.",
)


def _valid_key(provided: str | None, expected: str) -> bool:
    if provided is None:
        return False
    return secrets.compare_digest(provided, expected)


async def require_api_key(
    request: Request,
    provided_key: Annotated[str | None, Security(api_key_header)],
) -> str:
    expected = request.app.state.api_key
    if not _valid_key(provided_key, expected):
        raise APIError(
            "Chave de API ausente ou inválida.",
            code="invalid_api_key",
            status_code=401,
        )
    return provided_key


def websocket_key(websocket: WebSocket) -> str | None:
    return (
        websocket.headers.get(API_KEY_HEADER_NAME)
        or websocket.query_params.get("token")
    )


def validate_websocket_key(websocket: WebSocket) -> bool:
    expected = websocket.app.state.api_key
    return _valid_key(websocket_key(websocket), expected)
