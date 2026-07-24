from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence, TypedDict
from urllib.parse import urlsplit, urlunsplit

import httpx

from llm.provider import (
    ChatRequest,
    ChatResponse,
    GenerationOptions,
    LLMConfigurationError,
    LLMConnectionError,
    LLMMessage,
    LLMModelNotFoundError,
    LLMProvider,
    LLMResponseError,
    LLMTimeoutError,
    ModelInfo,
    ProviderHealth,
    ProviderKind,
    ProviderState,
    TokenUsage,
)


class ChatMessage(TypedDict):
    role: str
    content: str


class OllamaError(RuntimeError):
    """Erro compatível com a interface antiga do Alfred."""


class OllamaClient(LLMProvider):
    """
    Cliente do Ollama compatível com a arquitetura nova e com o código antigo.

    Compatibilidade preservada:
    - OllamaClient(url, model, timeout_seconds)
    - atributos url, model e timeout_seconds
    - chat(messages) -> str
    - ChatMessage e OllamaError continuam disponíveis
    """

    def __init__(
        self,
        url: str = "http://127.0.0.1:11434/api/chat",
        model: str = "qwen3:8b",
        timeout_seconds: float = 180.0,
        *,
        keep_alive: str = "10m",
        think: bool = False,
        default_temperature: float = 0.4,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        normalized_url = self._normalize_chat_url(
            url
        )

        if timeout_seconds <= 0:
            raise LLMConfigurationError(
                "timeout_seconds deve ser maior que zero."
            )

        if not 0.0 <= default_temperature <= 2.0:
            raise LLMConfigurationError(
                "default_temperature deve estar entre 0 e 2."
            )

        super().__init__(
            name="ollama",
            kind=ProviderKind.OLLAMA,
            base_url=self._server_root(
                normalized_url
            ),
            default_model=model,
            default_timeout_seconds=timeout_seconds,
        )

        self.url = normalized_url
        self.model = self.default_model
        self.timeout_seconds = self.default_timeout_seconds
        self.keep_alive = str(
            keep_alive
        ).strip() or "10m"
        self.think = bool(
            think
        )
        self.default_temperature = float(
            default_temperature
        )
        self.extra_headers = self._normalize_headers(
            extra_headers
        )

    @staticmethod
    def _normalize_chat_url(
        url: str,
    ) -> str:
        value = str(
            url
        ).strip().rstrip(
            "/"
        )

        if not value:
            raise LLMConfigurationError(
                "A URL do Ollama não pode estar vazia."
            )

        parts = urlsplit(
            value
        )

        if parts.scheme not in {
            "http",
            "https",
        } or not parts.netloc:
            raise LLMConfigurationError(
                "A URL do Ollama deve usar HTTP ou HTTPS."
            )

        path = parts.path.rstrip(
            "/"
        )

        if path in {
            "",
            "/api",
        }:
            path = "/api/chat"
        elif not path.endswith(
            "/api/chat"
        ):
            path = (
                f"{path}/api/chat"
                if "/api/" not in path
                else path
            )

        return urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                path,
                "",
                "",
            )
        )

    @staticmethod
    def _server_root(
        chat_url: str,
    ) -> str:
        parts = urlsplit(
            chat_url
        )

        return urlunsplit(
            (
                parts.scheme,
                parts.netloc,
                "",
                "",
                "",
            )
        ).rstrip(
            "/"
        )

    @staticmethod
    def _normalize_headers(
        headers: Mapping[str, str] | None,
    ) -> dict[str, str]:
        if headers is None:
            return {}

        normalized: dict[str, str] = {}

        for key, value in headers.items():
            name = str(
                key
            ).strip()
            content = str(
                value
            ).strip()

            if not name:
                raise LLMConfigurationError(
                    "O nome do cabeçalho não pode estar vazio."
                )

            if (
                "\r" in name
                or "\n" in name
                or "\r" in content
                or "\n" in content
            ):
                raise LLMConfigurationError(
                    "Cabeçalho HTTP inválido."
                )

            normalized[
                name
            ] = content

        return normalized

    def _headers(
        self,
    ) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Alfred-Local-Assistant/1.0",
            **self.extra_headers,
        }

    def _request(
        self,
        *,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        self._ensure_open()

        timeout = (
            self.default_timeout_seconds
            if timeout_seconds is None
            else float(
                timeout_seconds
            )
        )

        if timeout <= 0:
            raise LLMConfigurationError(
                "O timeout deve ser maior que zero."
            )

        try:
            with httpx.Client(
                timeout=timeout,
                headers=self._headers(),
            ) as client:
                response = client.request(
                    method=method.upper(),
                    url=url,
                    json=payload,
                )
                response.raise_for_status()

        except httpx.ConnectError as exc:
            raise LLMConnectionError(
                "Não foi possível conectar ao Ollama. "
                "Verifique se ele está instalado e em execução."
            ) from exc

        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                "O Ollama demorou demais para responder."
            ) from exc

        except httpx.HTTPStatusError as exc:
            message = self._http_error_message(
                exc.response
            )

            if (
                exc.response.status_code == 404
                and "model" in message.casefold()
            ):
                raise LLMModelNotFoundError(
                    message
                ) from exc

            raise LLMResponseError(
                f"O Ollama retornou HTTP "
                f"{exc.response.status_code}: {message}"
            ) from exc

        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Falha de comunicação com o Ollama: {exc}"
            ) from exc

        try:
            data = response.json()

        except ValueError as exc:
            raise LLMResponseError(
                "O Ollama retornou uma resposta JSON inválida."
            ) from exc

        if not isinstance(
            data,
            dict,
        ):
            raise LLMResponseError(
                "O Ollama retornou uma resposta inesperada."
            )

        return data

    @staticmethod
    def _http_error_message(
        response: httpx.Response,
    ) -> str:
        try:
            payload = response.json()

        except ValueError:
            payload = None

        if isinstance(
            payload,
            dict,
        ):
            error_value = payload.get(
                "error"
            )

            if error_value:
                return str(
                    error_value
                )

            message = payload.get(
                "message"
            )

            if message:
                return str(
                    message
                )

        text = response.text.strip()

        return (
            text
            if text
            else "erro sem detalhes"
        )

    @staticmethod
    def _usage(
        payload: Mapping[str, Any],
    ) -> TokenUsage:
        def nonnegative_int(
            key: str,
        ) -> int | None:
            value = payload.get(
                key
            )

            if value is None:
                return None

            try:
                converted = int(
                    value
                )

            except (
                TypeError,
                ValueError,
            ):
                return None

            return (
                converted
                if converted >= 0
                else None
            )

        prompt_tokens = nonnegative_int(
            "prompt_eval_count"
        )
        completion_tokens = nonnegative_int(
            "eval_count"
        )

        total_tokens = (
            prompt_tokens
            + completion_tokens
            if (
                prompt_tokens is not None
                and completion_tokens is not None
            )
            else None
        )

        return TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

    def _ollama_options(
        self,
        options: GenerationOptions,
    ) -> dict[str, Any]:
        result: dict[str, Any] = dict(
            options.extra
        )

        if options.temperature is not None:
            result[
                "temperature"
            ] = options.temperature
        elif "temperature" not in result:
            result[
                "temperature"
            ] = self.default_temperature

        if options.top_p is not None:
            result[
                "top_p"
            ] = options.top_p

        if options.max_tokens is not None:
            result[
                "num_predict"
            ] = options.max_tokens

        if options.seed is not None:
            result[
                "seed"
            ] = options.seed

        if options.stop:
            result[
                "stop"
            ] = list(
                options.stop
            )

        return result

    def generate(
        self,
        chat_request: ChatRequest,
    ) -> ChatResponse:
        self._ensure_open()

        if not isinstance(
            chat_request,
            ChatRequest,
        ):
            raise LLMConfigurationError(
                "chat_request deve ser uma instância de ChatRequest."
            )

        model = self.resolve_model(
            chat_request.model
        )
        payload = {
            "model": model,
            "messages": [
                message.to_dict()
                for message in chat_request.messages
            ],
            "stream": False,
            "think": self.think,
            "keep_alive": self.keep_alive,
            "options": self._ollama_options(
                chat_request.options
            ),
        }

        started = time.perf_counter()
        data = self._request(
            method="POST",
            url=self.url,
            payload=payload,
            timeout_seconds=(
                chat_request.options.timeout_seconds
            ),
        )
        latency = max(
            0.0,
            time.perf_counter()
            - started,
        )

        raw_message = data.get(
            "message"
        )

        if not isinstance(
            raw_message,
            dict,
        ):
            raise LLMResponseError(
                "O Ollama não retornou uma mensagem válida."
            )

        content = str(
            raw_message.get(
                "content",
                ""
            )
        ).strip()

        if not content:
            raise LLMResponseError(
                "O Ollama retornou uma resposta vazia."
            )

        response_model = str(
            data.get(
                "model",
                model,
            )
        ).strip() or model

        return ChatResponse(
            content=content,
            model=response_model,
            provider=self.name,
            finish_reason=(
                str(
                    data.get(
                        "done_reason"
                    )
                )
                if data.get(
                    "done_reason"
                ) is not None
                else None
            ),
            usage=self._usage(
                data
            ),
            created_at=(
                str(
                    data.get(
                        "created_at"
                    )
                )
                if data.get(
                    "created_at"
                ) is not None
                else datetime.now(
                    timezone.utc
                ).isoformat(
                    timespec="seconds"
                )
            ),
            latency_seconds=latency,
            request_id=chat_request.request_id,
            raw=data,
        )

    def list_models(
        self,
    ) -> tuple[ModelInfo, ...]:
        data = self._request(
            method="GET",
            url=f"{self.base_url}/api/tags",
            timeout_seconds=min(
                self.default_timeout_seconds,
                20.0,
            ),
        )

        raw_models = data.get(
            "models"
        )

        if not isinstance(
            raw_models,
            list,
        ):
            raise LLMResponseError(
                "O Ollama não retornou uma lista válida de modelos."
            )

        models: list[ModelInfo] = []

        for item in raw_models:
            if not isinstance(
                item,
                dict,
            ):
                continue

            model_id = str(
                item.get(
                    "name"
                )
                or item.get(
                    "model"
                )
                or ""
            ).strip()

            if not model_id:
                continue

            details = item.get(
                "details"
            )
            metadata = {
                key: value
                for key, value in item.items()
                if key not in {
                    "name",
                    "model",
                }
            }

            capabilities = {
                "chat",
            }

            family = ""

            if isinstance(
                details,
                dict,
            ):
                family = str(
                    details.get(
                        "family",
                        ""
                    )
                ).casefold()

            model_name_lower = model_id.casefold()

            if any(
                marker in model_name_lower
                for marker in (
                    "coder",
                    "code",
                    "deepseek-coder",
                )
            ):
                capabilities.add(
                    "code"
                )

            if any(
                marker in (
                    family
                    + " "
                    + model_name_lower
                )
                for marker in (
                    "qwen",
                    "llama",
                    "mistral",
                    "gemma",
                    "deepseek",
                )
            ):
                capabilities.add(
                    "reasoning"
                )

            models.append(
                ModelInfo(
                    model_id=model_id,
                    provider=self.name,
                    display_name=model_id,
                    capabilities=frozenset(
                        capabilities
                    ),
                    loaded=None,
                    metadata=metadata,
                )
            )

        return tuple(
            models
        )

    def health_check(
        self,
    ) -> ProviderHealth:
        started = time.perf_counter()

        try:
            models = self.list_models()

        except (
            LLMConnectionError,
            LLMTimeoutError,
            LLMResponseError,
        ) as exc:
            return ProviderHealth(
                provider=self.name,
                state=ProviderState.OFFLINE,
                message=str(
                    exc
                ),
                latency_seconds=max(
                    0.0,
                    time.perf_counter()
                    - started,
                ),
            )

        model_ids = tuple(
            model.model_id
            for model in models
        )
        default_available = (
            self.default_model
            in model_ids
        )

        return ProviderHealth(
            provider=self.name,
            state=(
                ProviderState.ONLINE
                if default_available
                else ProviderState.DEGRADED
            ),
            message=(
                "Ollama online e modelo padrão disponível."
                if default_available
                else (
                    "Ollama online, mas o modelo padrão "
                    "não aparece na lista instalada."
                )
            ),
            latency_seconds=max(
                0.0,
                time.perf_counter()
                - started,
            ),
            available_models=model_ids,
            metadata={
                "default_model": self.default_model,
                "default_model_available": default_available,
            },
        )

    def chat_response(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        model: str | None = None,
        options: GenerationOptions | None = None,
        request_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ChatResponse:
        try:
            return super().chat_response(
                messages,
                model=model,
                options=options,
                request_id=request_id,
                metadata=metadata,
            )

        except (
            LLMConnectionError,
            LLMTimeoutError,
            LLMModelNotFoundError,
            LLMResponseError,
            LLMConfigurationError,
        ) as exc:
            raise OllamaError(
                str(
                    exc
                )
            ) from exc

    def chat(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        model: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        seed: int | None = None,
        stop: Sequence[str] = (),
        timeout_seconds: float | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> str:
        options = GenerationOptions(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            seed=seed,
            stop=tuple(
                stop
            ),
            timeout_seconds=timeout_seconds,
            extra=dict(
                extra or {}
            ),
        )

        return self.chat_response(
            messages,
            model=model,
            options=options,
        ).content