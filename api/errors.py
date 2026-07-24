from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException


logger = logging.getLogger("alfred.api")


class APIError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "api_error",
        status_code: int = 400,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


def request_id_from(request: Request) -> str | None:
    return getattr(request.state, "request_id", None)


def error_payload(
    *,
    code: str,
    message: str,
    request_id: str | None,
    details: dict[str, Any] | list[Any] | None = None,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "request_id": request_id,
            "details": details,
        }
    }


def install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, error: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=error.status_code,
            content=error_payload(
                code=error.code,
                message=error.message,
                request_id=request_id_from(request),
                details=error.details,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        error: RequestValidationError,
    ) -> JSONResponse:
        details = [
            {
                "location": list(item.get("loc", ())),
                "message": item.get("msg", "Valor inválido."),
                "type": item.get("type", "validation_error"),
            }
            for item in error.errors()
        ]
        return JSONResponse(
            status_code=422,
            content=error_payload(
                code="validation_error",
                message="A requisição contém dados inválidos.",
                request_id=request_id_from(request),
                details=details,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request,
        error: StarletteHTTPException,
    ) -> JSONResponse:
        detail = error.detail
        message = detail if isinstance(detail, str) else "Erro HTTP."
        return JSONResponse(
            status_code=error.status_code,
            content=error_payload(
                code=f"http_{error.status_code}",
                message=message,
                request_id=request_id_from(request),
                details=None if isinstance(detail, str) else {"detail": detail},
            ),
            headers=error.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(
        request: Request,
        error: Exception,
    ) -> JSONResponse:
        logger.exception(
            "Erro inesperado na API. request_id=%s",
            request_id_from(request),
            exc_info=error,
        )
        return JSONResponse(
            status_code=500,
            content=error_payload(
                code="internal_error",
                message="O Alfred encontrou um erro interno ao processar a requisição.",
                request_id=request_id_from(request),
            ),
        )
