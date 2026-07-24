from __future__ import annotations

"""
Cliente HTTP síncrono usado pelo Alfred Desktop para conversar com a API local.

Esta primeira etapa apenas adiciona a camada de comunicação. O Desktop atual
continua usando o orchestrator diretamente até a etapa seguinte, quando o chat
será migrado para ``AlfredAPIClient.ask``.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping
from urllib.parse import urlsplit, urlunsplit

import httpx

from app.config import BASE_DIR


API_PREFIX = "/api/v1"
API_KEY_HEADER = "X-Alfred-API-Key"


def _environment_text(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value or default


def _environment_float(
    name: str,
    default: float,
    *,
    minimum: float,
) -> float:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default

    try:
        value = float(raw_value)
    except ValueError as error:
        raise ValueError(
            f"A variável {name} deve ser um número."
        ) from error

    if value < minimum:
        raise ValueError(
            f"A variável {name} deve ser maior ou igual a {minimum}."
        )
    return value


def _default_base_url() -> str:
    explicit_url = os.getenv("ALFRED_DESKTOP_API_URL", "").strip()
    if explicit_url:
        return explicit_url

    host = _environment_text("ALFRED_API_HOST", "127.0.0.1")
    port = _environment_text("ALFRED_API_PORT", "8765")

    # 0.0.0.0 e :: servem para o servidor escutar, mas não são destinos
    # apropriados para o cliente local.
    if host == "0.0.0.0":
        host = "127.0.0.1"
    elif host == "::":
        host = "::1"

    if ":" in host and not host.startswith("["):
        host = f"[{host}]"

    return f"http://{host}:{port}{API_PREFIX}"


def _normalize_base_url(value: str) -> str:
    text = value.strip().rstrip("/")
    if not text:
        raise ValueError("A URL da API do Desktop não pode ficar vazia.")

    parts = urlsplit(text)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ValueError(
            "A URL da API deve ser uma URL HTTP ou HTTPS válida."
        )

    path = parts.path.rstrip("/")
    if not path:
        path = API_PREFIX

    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            path,
            "",
            "",
        )
    )


@dataclass(frozen=True, slots=True)
class AlfredAPIClientConfig:
    """Configuração local e independente da janela Tkinter."""

    base_url: str = field(default_factory=_default_base_url)
    api_key: str | None = field(
        default_factory=lambda: os.getenv("ALFRED_API_KEY", "").strip() or None
    )
    api_key_path: Path = field(
        default_factory=lambda: Path(
            _environment_text(
                "ALFRED_API_KEY_PATH",
                str(BASE_DIR / "data" / "api_key.txt"),
            )
        ).expanduser()
    )
    timeout_seconds: float = field(
        default_factory=lambda: _environment_float(
            "ALFRED_DESKTOP_API_TIMEOUT_SECONDS",
            _environment_float(
                "ALFRED_REQUEST_TIMEOUT_SECONDS",
                180.0,
                minimum=1.0,
            ),
            minimum=1.0,
        )
    )
    connect_timeout_seconds: float = field(
        default_factory=lambda: _environment_float(
            "ALFRED_DESKTOP_API_CONNECT_TIMEOUT_SECONDS",
            5.0,
            minimum=0.1,
        )
    )

    def __post_init__(self) -> None:
        normalized_url = _normalize_base_url(self.base_url)
        resolved_key_path = self.api_key_path.expanduser().resolve()

        if self.api_key is not None and len(self.api_key) < 16:
            raise ValueError(
                "A chave configurada para a API deve ter pelo menos 16 caracteres."
            )

        object.__setattr__(self, "base_url", normalized_url)
        object.__setattr__(self, "api_key_path", resolved_key_path)


class AlfredAPIClientError(RuntimeError):
    """Erro base da comunicação Desktop ↔ API."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "desktop_api_error",
        status_code: int | None = None,
        request_id: str | None = None,
        details: dict[str, Any] | list[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.request_id = request_id
        self.details = details


class AlfredAPIConfigurationError(AlfredAPIClientError):
    """A configuração local impede que a chamada seja feita."""


class AlfredAPIConnectionError(AlfredAPIClientError):
    """A API local não pôde ser alcançada."""


class AlfredAPIAuthenticationError(AlfredAPIClientError):
    """A API rejeitou a chave local."""


class AlfredAPIResponseError(AlfredAPIClientError):
    """A API respondeu com erro ou com um corpo inválido."""


class AlfredAPIClient:
    """
    Cliente síncrono adequado ao ``BackgroundWorker`` do Desktop.

    O cliente não toca no orchestrator e não inicia o servidor. A API deve ser
    executada separadamente com ``python -m api``.
    """

    def __init__(
        self,
        config: AlfredAPIClientConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config or AlfredAPIClientConfig()
        self._explicit_api_key = self.config.api_key is not None
        self._api_key = self.config.api_key
        self._closed = False

        timeout = httpx.Timeout(
            self.config.timeout_seconds,
            connect=self.config.connect_timeout_seconds,
        )
        self._client = httpx.Client(
            base_url=self.config.base_url + "/",
            timeout=timeout,
            transport=transport,
            headers={
                "Accept": "application/json",
                "User-Agent": "Alfred-Desktop/1.0",
            },
        )

    @property
    def base_url(self) -> str:
        return self.config.base_url

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> AlfredAPIClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._client.close()

    def reload_api_key(self) -> str:
        """Relê ``data/api_key.txt`` sem armazenar a chave em logs."""

        if self._explicit_api_key:
            assert self.config.api_key is not None
            self._api_key = self.config.api_key
            return self._api_key

        path = self.config.api_key_path
        try:
            key = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError as error:
            raise AlfredAPIConfigurationError(
                "A chave da API ainda não existe. Inicie a API com "
                "'python -m api' para gerar data/api_key.txt.",
                code="api_key_not_found",
                details={"path": str(path)},
            ) from error
        except OSError as error:
            raise AlfredAPIConfigurationError(
                "Não foi possível ler a chave local da API.",
                code="api_key_read_error",
                details={"path": str(path)},
            ) from error

        if len(key) < 16:
            raise AlfredAPIConfigurationError(
                "A chave armazenada da API é inválida ou curta demais.",
                code="invalid_local_api_key",
                details={"path": str(path)},
            )

        self._api_key = key
        return key

    def _authorization_headers(self) -> dict[str, str]:
        key = self._api_key or self.reload_api_key()
        return {API_KEY_HEADER: key}

    @staticmethod
    def _error_from_response(
        response: httpx.Response,
    ) -> AlfredAPIClientError:
        message = f"A API respondeu com HTTP {response.status_code}."
        code = f"http_{response.status_code}"
        request_id: str | None = response.headers.get("X-Request-ID")
        details: dict[str, Any] | list[Any] | None = None

        try:
            payload = response.json()
        except ValueError:
            payload = None

        if isinstance(payload, dict):
            error_body = payload.get("error")
            if isinstance(error_body, dict):
                message = str(error_body.get("message") or message)
                code = str(error_body.get("code") or code)
                request_id = str(error_body.get("request_id") or request_id or "") or None
                raw_details = error_body.get("details")
                if isinstance(raw_details, (dict, list)):
                    details = raw_details

        error_type: type[AlfredAPIClientError]
        if response.status_code in {401, 403}:
            error_type = AlfredAPIAuthenticationError
        else:
            error_type = AlfredAPIResponseError

        return error_type(
            message,
            code=code,
            status_code=response.status_code,
            request_id=request_id,
            details=details,
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        authenticated: bool = True,
        params: Mapping[str, Any] | list[tuple[str, Any]] | None = None,
        json_body: Mapping[str, Any] | None = None,
        retry_authentication: bool = True,
    ) -> dict[str, Any]:
        if self._closed:
            raise AlfredAPIConfigurationError(
                "O cliente da API do Desktop já foi encerrado.",
                code="client_closed",
            )

        headers = self._authorization_headers() if authenticated else None

        try:
            response = self._client.request(
                method,
                path.lstrip("/"),
                params=params,
                json=json_body,
                headers=headers,
            )
        except httpx.TimeoutException as error:
            raise AlfredAPIConnectionError(
                "A API local demorou mais que o limite configurado para responder.",
                code="api_timeout",
                details={"base_url": self.base_url},
            ) from error
        except httpx.RequestError as error:
            raise AlfredAPIConnectionError(
                "Não foi possível conectar à API local do Alfred. "
                "Confirme se 'python -m api' está em execução.",
                code="api_unavailable",
                details={"base_url": self.base_url},
            ) from error

        if response.status_code in {401, 403} and authenticated:
            # A API pode ter sido reiniciada e gerado uma nova chave. Quando a
            # chave não veio explicitamente do ambiente, relê o arquivo uma vez.
            if retry_authentication and not self._explicit_api_key:
                self._api_key = None
                self.reload_api_key()
                return self._request(
                    method,
                    path,
                    authenticated=authenticated,
                    params=params,
                    json_body=json_body,
                    retry_authentication=False,
                )

        if response.is_error:
            raise self._error_from_response(response)

        if response.status_code == 204 or not response.content:
            return {}

        try:
            payload = response.json()
        except ValueError as error:
            raise AlfredAPIResponseError(
                "A API retornou uma resposta que não é JSON válido.",
                code="invalid_json_response",
                status_code=response.status_code,
                request_id=response.headers.get("X-Request-ID"),
            ) from error

        if not isinstance(payload, dict):
            raise AlfredAPIResponseError(
                "A API retornou um formato de resposta inesperado.",
                code="invalid_response_shape",
                status_code=response.status_code,
            )

        return payload

    # Saúde da API ---------------------------------------------------------

    def health(self) -> dict[str, Any]:
        return self._request("GET", "health", authenticated=False)

    def ready(self) -> bool:
        payload = self._request("GET", "ready", authenticated=False)
        return bool(payload.get("ready", False))

    # Chat -----------------------------------------------------------------

    def chat(self, message: str) -> dict[str, Any]:
        text = message.strip()
        if not text:
            raise ValueError("A mensagem não pode ficar vazia.")
        return self._request(
            "POST",
            "chat",
            json_body={"message": text},
        )

    def ask(self, message: str) -> str:
        """Compatível com a assinatura atual ``orchestrator.ask(message)``."""

        payload = self.chat(message)
        response = payload.get("response")
        if not isinstance(response, str) or not response.strip():
            raise AlfredAPIResponseError(
                "A resposta do chat não contém texto válido.",
                code="invalid_chat_response",
                request_id=str(payload.get("request_id") or "") or None,
            )
        return response

    # Histórico ------------------------------------------------------------

    def memory_messages(self, *, limit: int = 50) -> dict[str, Any]:
        return self._request(
            "GET",
            "memory/messages",
            params={"limit": limit},
        )

    def clear_memory_messages(self) -> dict[str, Any]:
        return self._request("DELETE", "memory/messages")

    # Provedores e modos ---------------------------------------------------

    def provider_status(self, *, force: bool = False) -> dict[str, Any]:
        return self._request(
            "GET",
            "providers",
            params={"force": force},
        )

    def mode_status(self, *, force_check: bool = False) -> dict[str, Any]:
        return self._request(
            "GET",
            "modes/status",
            params={"force_check": force_check},
        )

    def set_mode_preference(
        self,
        preference: Literal["auto", "offline", "online"],
    ) -> dict[str, Any]:
        return self._request(
            "PUT",
            "modes/preference",
            json_body={"preference": preference},
        )

    def privacy_check(
        self,
        text: str,
        *,
        online_action: Literal[
            "public_search",
            "open_public_site",
            "remote_llm",
            "external_tts",
            "external_stt",
            "generic_network",
        ] = "generic_network",
        confirmed_online: bool = False,
        contains_file_content: bool = False,
        contains_memory: bool = False,
        contains_personal_data: bool = False,
        force_connectivity_check: bool = False,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "modes/privacy/check",
            json_body={
                "text": text,
                "online_action": online_action,
                "confirmed_online": confirmed_online,
                "contains_file_content": contains_file_content,
                "contains_memory": contains_memory,
                "contains_personal_data": contains_personal_data,
                "force_connectivity_check": force_connectivity_check,
            },
        )

    # Tarefas --------------------------------------------------------------

    def list_tasks(
        self,
        *,
        statuses: tuple[str, ...] | list[str] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: list[tuple[str, Any]] = [
            ("limit", limit),
            ("offset", offset),
        ]
        if statuses:
            params.extend(("status", status) for status in statuses)
        return self._request("GET", "tasks", params=params)

    def create_task(
        self,
        user_request: str,
        *,
        context: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"user_request": user_request}
        if context is not None:
            body["context"] = context
        return self._request("POST", "tasks", json_body=body)

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self._request("GET", f"tasks/{task_id}")

    def execute_task(
        self,
        task_id: str,
        *,
        until_blocked: bool = True,
        max_steps: int = 50,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"tasks/{task_id}/execute",
            json_body={
                "until_blocked": until_blocked,
                "max_steps": max_steps,
            },
        )

    def approve_task(
        self,
        task_id: str,
        *,
        approved_by: str = "desktop_user",
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"approved_by": approved_by}
        if ttl_seconds is not None:
            body["ttl_seconds"] = ttl_seconds
        return self._request(
            "POST",
            f"tasks/{task_id}/approve",
            json_body=body,
        )

    def deny_task(self, task_id: str, *, reason: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"tasks/{task_id}/deny",
            json_body={"reason": reason},
        )

    def pause_task(self, task_id: str) -> dict[str, Any]:
        return self._request("POST", f"tasks/{task_id}/pause")

    def resume_task(self, task_id: str) -> dict[str, Any]:
        return self._request("POST", f"tasks/{task_id}/resume")

    def cancel_task(self, task_id: str, *, reason: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"tasks/{task_id}/cancel",
            json_body={"reason": reason},
        )

    def recover_task(self, task_id: str) -> dict[str, Any]:
        return self._request("POST", f"tasks/{task_id}/recover")

    # Processos ------------------------------------------------------------

    def process_status(self) -> dict[str, Any]:
        return self._request("GET", "processes/status")

    def list_processes(
        self,
        *,
        query: str | None = None,
        sort_by: Literal[
            "cpu",
            "memory",
            "memory_percent",
            "name",
            "pid",
            "started",
        ] = "memory",
        descending: bool = True,
        limit: int = 50,
        sample_seconds: float = 0.15,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "sort_by": sort_by,
            "descending": descending,
            "limit": limit,
            "sample_seconds": sample_seconds,
        }
        if query is not None:
            params["query"] = query
        return self._request("GET", "processes", params=params)

    def process_information(
        self,
        process_id: int,
        *,
        sample_seconds: float = 0.15,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"processes/{process_id}",
            params={"sample_seconds": sample_seconds},
        )

    def monitor_process(
        self,
        process_id: int,
        *,
        duration_seconds: float = 5.0,
        interval_seconds: float = 1.0,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"processes/{process_id}/monitor",
            json_body={
                "duration_seconds": duration_seconds,
                "interval_seconds": interval_seconds,
            },
        )

    def terminate_process(
        self,
        process_id: int,
        *,
        confirmed: bool = False,
        force: bool = False,
        expected_create_time: float | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "confirmed": confirmed,
            "force": force,
        }
        if expected_create_time is not None:
            body["expected_create_time"] = expected_create_time
        return self._request(
            "POST",
            f"processes/{process_id}/terminate",
            json_body=body,
        )


    def list_authorizations(self) -> dict[str, Any]:
        return self._request("GET", "authorizations")

    def approve_authorization(
        self,
        authorization_id: str,
        *,
        approved_by: str = "desktop_user",
        ttl_seconds: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"approved_by": approved_by}
        if ttl_seconds is not None:
            body["ttl_seconds"] = int(ttl_seconds)
        return self._request(
            "POST",
            f"authorizations/{authorization_id}/approve",
            json_body=body,
        )

    def deny_authorization(
        self,
        authorization_id: str,
        *,
        reason: str = "Negada pelo usuário no Alfred Desktop.",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"authorizations/{authorization_id}/deny",
            json_body={"reason": reason},
        )

    def history(
        self,
        *,
        category: Literal["all", "conversation", "memory", "tasks", "audit"] = "all",
        limit: int = 200,
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            "history",
            params={"category": category, "limit": int(limit)},
        )

    def runtime_settings(self) -> dict[str, Any]:
        return self._request("GET", "settings")

    def update_runtime_settings(
        self,
        *,
        mode_preference: Literal["auto", "offline", "online"] | None = None,
        provider_order: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if mode_preference is not None:
            body["mode_preference"] = mode_preference
        if provider_order is not None:
            body["provider_order"] = provider_order
        return self._request("PUT", "settings", json_body=body)

    def runtime_status(self) -> dict[str, Any]:
        return self._request("GET", "status")




__all__ = [
    "AlfredAPIAuthenticationError",
    "AlfredAPIClient",
    "AlfredAPIClientConfig",
    "AlfredAPIClientError",
    "AlfredAPIConfigurationError",
    "AlfredAPIConnectionError",
    "AlfredAPIResponseError",
]

