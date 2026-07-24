from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from api.errors import error_payload


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()

        response = await call_next(request)
        duration_ms = (time.perf_counter() - started) * 1000.0
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{duration_ms:.2f}"
        response.headers["Cache-Control"] = "no-store"
        return response


class RequestPolicyMiddleware(BaseHTTPMiddleware):
    def __init__(
        self,
        app,
        *,
        requests_per_minute: int,
        max_request_bytes: int,
    ) -> None:
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.max_request_bytes = max_request_bytes
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()
        self._exempt_paths = {
            "/",
            "/docs",
            "/docs/oauth2-redirect",
            "/redoc",
            "/openapi.json",
            "/api/v1/health",
            "/api/v1/ready",
        }

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = getattr(request.state, "request_id", None)

        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                body_size = int(content_length)
            except ValueError:
                body_size = -1

            if body_size < 0:
                return JSONResponse(
                    status_code=400,
                    content=error_payload(
                        code="invalid_content_length",
                        message="Cabeçalho Content-Length inválido.",
                        request_id=request_id,
                    ),
                )

            if body_size > self.max_request_bytes:
                return JSONResponse(
                    status_code=413,
                    content=error_payload(
                        code="request_too_large",
                        message="A requisição ultrapassa o limite permitido.",
                        request_id=request_id,
                        details={"max_request_bytes": self.max_request_bytes},
                    ),
                )

        if request.url.path not in self._exempt_paths:
            client = request.client.host if request.client else "unknown"
            now = time.monotonic()
            cutoff = now - 60.0

            async with self._lock:
                history = self._requests[client]
                while history and history[0] <= cutoff:
                    history.popleft()

                if len(history) >= self.requests_per_minute:
                    retry_after = max(1, int(60.0 - (now - history[0])))
                    return JSONResponse(
                        status_code=429,
                        content=error_payload(
                            code="rate_limit_exceeded",
                            message="Limite temporário de requisições atingido.",
                            request_id=request_id,
                            details={"retry_after_seconds": retry_after},
                        ),
                        headers={"Retry-After": str(retry_after)},
                    )

                history.append(now)

        return await call_next(request)
