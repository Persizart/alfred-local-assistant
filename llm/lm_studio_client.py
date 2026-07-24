from __future__ import annotations

import json
import socket
import time
from typing import Any, Mapping
from urllib import error, request

from llm.provider import (
    ChatRequest,
    ChatResponse,
    LLMConfigurationError,
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMProvider,
    LLMResponseError,
    LLMTimeoutError,
    ModelInfo,
    ProviderHealth,
    ProviderKind,
    ProviderState,
    TokenUsage,
    LLMProvider,
    LLMProviderError,
    LLMResponseError,
)


class LMStudioClient(LLMProvider):
    """
    Cliente OpenAI-compatible para o servidor local do LM Studio.

    Endpoints usados:
    - GET  /v1/models
    - POST /v1/chat/completions

    O cliente não ativa streaming e não envia dados para serviços externos
    quando base_url aponta para o servidor local padrão.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:1234/v1",
        default_model: str = "local-model",
        api_key: str | None = None,
        timeout_seconds: float = 120.0,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        normalized_base_url = self._normalize_base_url(
            base_url
        )

        super().__init__(
            name="lm_studio",
            kind=ProviderKind.LM_STUDIO,
            base_url=normalized_base_url,
            default_model=default_model,
            default_timeout_seconds=timeout_seconds,
        )

        self.api_key = (
            str(api_key).strip()
            if api_key is not None
            and str(api_key).strip()
            else None
        )

        self.extra_headers = self._normalize_headers(
            extra_headers
        )

    @staticmethod
    def _normalize_base_url(
        base_url: str,
    ) -> str:
        value = str(
            base_url
        ).strip().rstrip(
            "/"
        )

        if not value:
            raise LLMConfigurationError(
                "base_url do LM Studio não pode estar vazio."
            )

        if not value.startswith(
            (
                "http://",
                "https://",
            )
        ):
            raise LLMConfigurationError(
                "base_url do LM Studio deve usar HTTP ou HTTPS."
            )

        if not value.endswith(
            "/v1"
        ):
            value = (
                f"{value}/v1"
            )

        return value

    @staticmethod
    def _normalize_headers(
        headers: Mapping[str, str] | None,
    ) -> dict[str, str]:
        if headers is None:
            return {}

        if not isinstance(
            headers,
            Mapping,
        ):
            raise LLMConfigurationError(
                "extra_headers deve ser um objeto."
            )

        normalized: dict[
            str,
            str,
        ] = {}

        for key, value in headers.items():
            header_name = str(
                key
            ).strip()
            header_value = str(
                value
            ).strip()

            if not header_name:
                raise LLMConfigurationError(
                    "O nome de um cabeçalho não pode estar vazio."
                )

            if "\r" in header_name or "\n" in header_name:
                raise LLMConfigurationError(
                    "Nome de cabeçalho inválido."
                )

            if "\r" in header_value or "\n" in header_value:
                raise LLMConfigurationError(
                    "Valor de cabeçalho inválido."
                )

            normalized[
                header_name
            ] = header_value

        return normalized

    def _headers(
        self,
    ) -> dict[str, str]:
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": "Alfred-Local-Assistant/1.0",
        }

        if self.api_key is not None:
            headers[
                "Authorization"
            ] = f"Bearer {self.api_key}"

        headers.update(
            self.extra_headers
        )

        return headers

    @staticmethod
    def _response_error_message(
        payload: Any,
        *,
        fallback: str,
    ) -> str:
        if isinstance(
            payload,
            dict,
        ):
            raw_error = payload.get(
                "error"
            )

            if isinstance(
                raw_error,
                dict,
            ):
                message = raw_error.get(
                    "message"
                )

                if message:
                    return str(
                        message
                    )

            if raw_error:
                return str(
                    raw_error
                )

            message = payload.get(
                "message"
            )

            if message:
                return str(
                    message
                )

        return fallback

    def _request_json(
        self,
        *,
        method: str,
        endpoint: str,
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

        url = (
            f"{self.base_url}/"
            f"{endpoint.lstrip('/')}"
        )

        body: bytes | None = None

        if payload is not None:
            try:
                body = json.dumps(
                    payload,
                    ensure_ascii=False,
                ).encode(
                    "utf-8"
                )

            except (
                TypeError,
                ValueError,
            ) as exc:
                raise LLMConfigurationError(
                    "A requisição não pode ser serializada em JSON."
                ) from exc

        http_request = request.Request(
            url=url,
            data=body,
            headers=self._headers(),
            method=method.upper(),
        )

        try:
            with request.urlopen(
                http_request,
                timeout=timeout,
            ) as response:
                raw_body = response.read()

        except error.HTTPError as exc:
            raw_error = exc.read()

            try:
                decoded_error = json.loads(
                    raw_error.decode(
                        "utf-8",
                        errors="replace",
                    )
                )

            except json.JSONDecodeError:
                decoded_error = raw_error.decode(
                    "utf-8",
                    errors="replace",
                )

            message = self._response_error_message(
                decoded_error,
                fallback=(
                    f"LM Studio retornou HTTP {exc.code}."
                ),
            )

            if exc.code == 404 and "model" in message.lower():
                raise LLMModelNotFoundError(
                    message
                ) from exc

            raise LLMResponseError(
                f"LM Studio retornou HTTP {exc.code}: {message}"
            ) from exc

        except (
            TimeoutError,
            socket.timeout,
        ) as exc:
            raise LLMTimeoutError(
                "O LM Studio não respondeu dentro do tempo permitido."
            ) from exc

        except (
            error.URLError,
            ConnectionError,
            OSError,
        ) as exc:
            reason = getattr(
                exc,
                "reason",
                exc,
            )

            if isinstance(
                reason,
                (
                    TimeoutError,
                    socket.timeout,
                ),
            ):
                raise LLMTimeoutError(
                    "O LM Studio não respondeu dentro do tempo permitido."
                ) from exc

            raise LLMConnectionError(
                f"Não foi possível conectar ao LM Studio em "
                f"'{self.base_url}': {reason}"
            ) from exc

        try:
            decoded = json.loads(
                raw_body.decode(
                    "utf-8"
                )
            )

        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            raise LLMResponseError(
                "O LM Studio retornou uma resposta JSON inválida."
            ) from exc

        if not isinstance(
            decoded,
            dict,
        ):
            raise LLMResponseError(
                "O LM Studio retornou uma resposta inesperada."
            )

        return decoded

    @staticmethod
    def _message_content(
        raw_content: Any,
    ) -> str:
        if isinstance(
            raw_content,
            str,
        ):
            return raw_content

        if isinstance(
            raw_content,
            list,
        ):
            parts: list[
                str
            ] = []

            for item in raw_content:
                if isinstance(
                    item,
                    str,
                ):
                    parts.append(
                        item
                    )
                    continue

                if isinstance(
                    item,
                    dict,
                ):
                    text = item.get(
                        "text"
                    )

                    if text is not None:
                        parts.append(
                            str(
                                text
                            )
                        )

            return "".join(
                parts
            )

        if raw_content is None:
            return ""

        return str(
            raw_content
        )

    @staticmethod
    def _usage(
        payload: Any,
    ) -> TokenUsage:
        if not isinstance(
            payload,
            dict,
        ):
            return TokenUsage()

        def optional_int(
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

        return TokenUsage(
            prompt_tokens=optional_int(
                "prompt_tokens"
            ),
            completion_tokens=optional_int(
                "completion_tokens"
            ),
            total_tokens=optional_int(
                "total_tokens"
            ),
        )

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

        options = chat_request.options.to_openai_dict()

        payload: dict[
            str,
            Any,
        ] = dict(
            options
        )

        # Estes campos não podem ser substituídos por options.extra.
        payload[
            "model"
        ] = model
        payload[
            "messages"
        ] = [
            message.to_dict()
            for message in chat_request.messages
        ]
        payload[
            "stream"
        ] = False

        started = time.perf_counter()

        response = self._request_json(
            method="POST",
            endpoint="chat/completions",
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

        choices = response.get(
            "choices"
        )

        if not isinstance(
            choices,
            list,
        ) or not choices:
            raise LLMResponseError(
                "O LM Studio não retornou nenhuma alternativa de resposta."
            )

        first_choice = choices[
            0
        ]

        if not isinstance(
            first_choice,
            dict,
        ):
            raise LLMResponseError(
                "A alternativa retornada pelo LM Studio é inválida."
            )

        raw_message = first_choice.get(
            "message"
        )

        if not isinstance(
            raw_message,
            dict,
        ):
            raise LLMResponseError(
                "O LM Studio não retornou uma mensagem válida."
            )

        content = self._message_content(
            raw_message.get(
                "content"
            )
        )

        if not content.strip():
            refusal = raw_message.get(
                "refusal"
            )

            if refusal:
                content = str(
                    refusal
                )

        response_model = str(
            response.get(
                "model",
                model,
            )
        ).strip() or model

        request_id = (
            chat_request.request_id
            or (
                str(
                    response.get(
                        "id"
                    )
                )
                if response.get(
                    "id"
                ) is not None
                else None
            )
        )

        return ChatResponse(
            content=content,
            model=response_model,
            provider=self.name,
            finish_reason=(
                str(
                    first_choice.get(
                        "finish_reason"
                    )
                )
                if first_choice.get(
                    "finish_reason"
                ) is not None
                else None
            ),
            usage=self._usage(
                response.get(
                    "usage"
                )
            ),
            latency_seconds=latency,
            request_id=request_id,
            raw=response,
        )

    def list_models(
        self,
    ) -> tuple[ModelInfo, ...]:
        response = self._request_json(
            method="GET",
            endpoint="models",
            timeout_seconds=min(
                self.default_timeout_seconds,
                20.0,
            ),
        )

        raw_models = response.get(
            "data"
        )

        if not isinstance(
            raw_models,
            list,
        ):
            raise LLMResponseError(
                "O LM Studio não retornou uma lista válida de modelos."
            )

        models: list[
            ModelInfo
        ] = []

        for item in raw_models:
            if not isinstance(
                item,
                dict,
            ):
                continue

            model_id = str(
                item.get(
                    "id",
                    ""
                )
            ).strip()

            if not model_id:
                continue

            models.append(
                ModelInfo(
                    model_id=model_id,
                    provider=self.name,
                    display_name=(
                        str(
                            item.get(
                                "name"
                            )
                        )
                        if item.get(
                            "name"
                        ) is not None
                        else model_id
                    ),
                    context_window=(
                        int(
                            item[
                                "context_length"
                            ]
                        )
                        if isinstance(
                            item.get(
                                "context_length"
                            ),
                            int,
                        )
                        and item[
                            "context_length"
                        ] > 0
                        else None
                    ),
                    loaded=True,
                    metadata={
                        key: value
                        for key, value in item.items()
                        if key
                        not in {
                            "id",
                            "name",
                            "context_length",
                        }
                    },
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

        except LLMProviderError as exc:
            latency = max(
                0.0,
                time.perf_counter()
                - started,
            )

            return ProviderHealth(
                provider=self.name,
                state=ProviderState.OFFLINE,
                message=str(
                    exc
                ),
                latency_seconds=latency,
            )

        latency = max(
            0.0,
            time.perf_counter()
            - started,
        )

        model_ids = tuple(
            model.model_id
            for model in models
        )

        if not model_ids:
            return ProviderHealth(
                provider=self.name,
                state=ProviderState.DEGRADED,
                message=(
                    "O servidor do LM Studio está acessível, "
                    "mas nenhum modelo foi encontrado."
                ),
                latency_seconds=latency,
                available_models=(),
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
                "LM Studio online e modelo padrão disponível."
                if default_available
                else (
                    "LM Studio online, mas o modelo padrão "
                    "não aparece na lista atual."
                )
            ),
            latency_seconds=latency,
            available_models=model_ids,
            metadata={
                "default_model": self.default_model,
                "default_model_available": default_available,
            },
        )