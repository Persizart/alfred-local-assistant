from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Iterable, Mapping, Sequence


class LLMProviderError(RuntimeError):
    """Erro geral de um provedor de modelo de linguagem."""


class LLMConfigurationError(LLMProviderError):
    """A configuração do provedor é inválida."""


class LLMConnectionError(LLMProviderError):
    """Não foi possível conectar ao servidor do provedor."""


class LLMTimeoutError(LLMProviderError):
    """O servidor não respondeu dentro do tempo permitido."""


class LLMResponseError(LLMProviderError):
    """O servidor retornou uma resposta inválida ou incompleta."""


class LLMModelNotFoundError(LLMProviderError):
    """O modelo solicitado não está disponível no provedor."""


class ProviderKind(StrEnum):
    OLLAMA = "ollama"
    LM_STUDIO = "lm_studio"
    VLLM = "vllm"
    CUSTOM = "custom"


class ProviderState(StrEnum):
    ONLINE = "online"
    DEGRADED = "degraded"
    OFFLINE = "offline"
    UNKNOWN = "unknown"


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def _clean_text(
    value: Any,
    *,
    field_name: str,
    required: bool = True,
) -> str:
    if value is None:
        if required:
            raise LLMConfigurationError(
                f"O campo '{field_name}' é obrigatório."
            )

        return ""

    text = str(
        value
    ).strip()

    if required and not text:
        raise LLMConfigurationError(
            f"O campo '{field_name}' não pode estar vazio."
        )

    return text


def _json_safe(
    value: Any,
) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
        )

    except (
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise LLMConfigurationError(
            "O valor não pode ser serializado em JSON."
        ) from error


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: MessageRole
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        try:
            role = MessageRole(
                self.role
            )

        except ValueError as error:
            raise LLMConfigurationError(
                f"Função de mensagem inválida: {self.role}"
            ) from error

        content = str(
            self.content
        )

        if not content.strip():
            raise LLMConfigurationError(
                "O conteúdo da mensagem não pode estar vazio."
            )

        name = (
            _clean_text(
                self.name,
                field_name="name",
            )
            if self.name is not None
            else None
        )

        tool_call_id = (
            _clean_text(
                self.tool_call_id,
                field_name="tool_call_id",
            )
            if self.tool_call_id is not None
            else None
        )

        metadata = _json_safe(
            self.metadata
        )

        if not isinstance(
            metadata,
            dict,
        ):
            raise LLMConfigurationError(
                "metadata da mensagem deve ser um objeto."
            )

        object.__setattr__(
            self,
            "role",
            role,
        )
        object.__setattr__(
            self,
            "content",
            content,
        )
        object.__setattr__(
            self,
            "name",
            name,
        )
        object.__setattr__(
            self,
            "tool_call_id",
            tool_call_id,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    def to_dict(
        self,
        *,
        include_metadata: bool = False,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "role": self.role.value,
            "content": self.content,
        }

        if self.name is not None:
            data[
                "name"
            ] = self.name

        if self.tool_call_id is not None:
            data[
                "tool_call_id"
            ] = self.tool_call_id

        if include_metadata and self.metadata:
            data[
                "metadata"
            ] = _json_safe(
                self.metadata
            )

        return data

    @classmethod
    def from_value(
        cls,
        value: LLMMessage | Mapping[str, Any] | object,
    ) -> LLMMessage:
        if isinstance(
            value,
            LLMMessage,
        ):
            return value

        if isinstance(
            value,
            Mapping,
        ):
            return cls(
                role=MessageRole(
                    value.get(
                        "role",
                        MessageRole.USER.value,
                    )
                ),
                content=str(
                    value.get(
                        "content",
                        ""
                    )
                ),
                name=(
                    str(
                        value["name"]
                    )
                    if value.get(
                        "name"
                    ) is not None
                    else None
                ),
                tool_call_id=(
                    str(
                        value["tool_call_id"]
                    )
                    if value.get(
                        "tool_call_id"
                    ) is not None
                    else None
                ),
                metadata=(
                    dict(
                        value.get(
                            "metadata",
                            {},
                        )
                    )
                ),
            )

        role = getattr(
            value,
            "role",
            None,
        )
        content = getattr(
            value,
            "content",
            None,
        )

        if role is None or content is None:
            raise LLMConfigurationError(
                "A mensagem precisa fornecer 'role' e 'content'."
            )

        role_value = getattr(
            role,
            "value",
            role,
        )

        return cls(
            role=MessageRole(
                str(
                    role_value
                )
            ),
            content=str(
                content
            ),
            name=getattr(
                value,
                "name",
                None,
            ),
            tool_call_id=getattr(
                value,
                "tool_call_id",
                None,
            ),
        )


@dataclass(frozen=True, slots=True)
class GenerationOptions:
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    seed: int | None = None
    stop: tuple[str, ...] = ()
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    timeout_seconds: float | None = None
    extra: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if (
            self.temperature is not None
            and not 0.0 <= self.temperature <= 2.0
        ):
            raise LLMConfigurationError(
                "temperature deve estar entre 0 e 2."
            )

        if (
            self.top_p is not None
            and not 0.0 < self.top_p <= 1.0
        ):
            raise LLMConfigurationError(
                "top_p deve estar entre 0 (exclusivo) e 1."
            )

        if (
            self.max_tokens is not None
            and self.max_tokens < 1
        ):
            raise LLMConfigurationError(
                "max_tokens deve ser maior ou igual a 1."
            )

        if (
            self.timeout_seconds is not None
            and self.timeout_seconds <= 0
        ):
            raise LLMConfigurationError(
                "timeout_seconds deve ser maior que zero."
            )

        stop = tuple(
            _clean_text(
                item,
                field_name="stop",
            )
            for item in self.stop
        )

        extra = _json_safe(
            self.extra
        )

        if not isinstance(
            extra,
            dict,
        ):
            raise LLMConfigurationError(
                "extra deve ser um objeto."
            )

        object.__setattr__(
            self,
            "stop",
            stop,
        )
        object.__setattr__(
            self,
            "extra",
            extra,
        )

    def to_openai_dict(
        self,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {}

        optional_values = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "frequency_penalty": self.frequency_penalty,
            "presence_penalty": self.presence_penalty,
        }

        for key, value in optional_values.items():
            if value is not None:
                data[
                    key
                ] = value

        if self.stop:
            data[
                "stop"
            ] = list(
                self.stop
            )

        data.update(
            self.extra
        )

        return data


@dataclass(frozen=True, slots=True)
class ChatRequest:
    messages: tuple[LLMMessage, ...]
    model: str | None = None
    options: GenerationOptions = field(
        default_factory=GenerationOptions
    )
    request_id: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        messages = tuple(
            LLMMessage.from_value(
                message
            )
            for message in self.messages
        )

        if not messages:
            raise LLMConfigurationError(
                "A requisição deve possuir pelo menos uma mensagem."
            )

        model = (
            _clean_text(
                self.model,
                field_name="model",
            )
            if self.model is not None
            else None
        )

        request_id = (
            _clean_text(
                self.request_id,
                field_name="request_id",
            )
            if self.request_id is not None
            else None
        )

        metadata = _json_safe(
            self.metadata
        )

        if not isinstance(
            metadata,
            dict,
        ):
            raise LLMConfigurationError(
                "metadata da requisição deve ser um objeto."
            )

        object.__setattr__(
            self,
            "messages",
            messages,
        )
        object.__setattr__(
            self,
            "model",
            model,
        )
        object.__setattr__(
            self,
            "request_id",
            request_id,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        model: str | None = None,
        options: GenerationOptions | None = None,
        request_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ChatRequest:
        return cls(
            messages=tuple(
                LLMMessage.from_value(
                    message
                )
                for message in messages
            ),
            model=model,
            options=(
                options
                if options is not None
                else GenerationOptions()
            ),
            request_id=request_id,
            metadata=dict(
                metadata or {}
            ),
        )


@dataclass(frozen=True, slots=True)
class TokenUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    def __post_init__(self) -> None:
        for field_name, value in (
            (
                "prompt_tokens",
                self.prompt_tokens,
            ),
            (
                "completion_tokens",
                self.completion_tokens,
            ),
            (
                "total_tokens",
                self.total_tokens,
            ),
        ):
            if value is not None and value < 0:
                raise LLMResponseError(
                    f"{field_name} não pode ser negativo."
                )

    def to_dict(
        self,
    ) -> dict[str, int | None]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class ChatResponse:
    content: str
    model: str
    provider: str
    finish_reason: str | None = None
    usage: TokenUsage = field(
        default_factory=TokenUsage
    )
    created_at: str = field(
        default_factory=_utc_now
    )
    latency_seconds: float | None = None
    request_id: str | None = None
    raw: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        content = str(
            self.content
        )

        if not content.strip():
            raise LLMResponseError(
                "A resposta do modelo está vazia."
            )

        model = _clean_text(
            self.model,
            field_name="model",
        )
        provider = _clean_text(
            self.provider,
            field_name="provider",
        )

        if (
            self.latency_seconds is not None
            and self.latency_seconds < 0
        ):
            raise LLMResponseError(
                "latency_seconds não pode ser negativo."
            )

        raw = _json_safe(
            self.raw
        )

        if not isinstance(
            raw,
            dict,
        ):
            raise LLMResponseError(
                "raw deve ser um objeto."
            )

        object.__setattr__(
            self,
            "content",
            content,
        )
        object.__setattr__(
            self,
            "model",
            model,
        )
        object.__setattr__(
            self,
            "provider",
            provider,
        )
        object.__setattr__(
            self,
            "raw",
            raw,
        )

    def to_dict(
        self,
        *,
        include_raw: bool = False,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "finish_reason": self.finish_reason,
            "usage": self.usage.to_dict(),
            "created_at": self.created_at,
            "latency_seconds": self.latency_seconds,
            "request_id": self.request_id,
        }

        if include_raw:
            data[
                "raw"
            ] = _json_safe(
                self.raw
            )

        return data


@dataclass(frozen=True, slots=True)
class ModelInfo:
    model_id: str
    provider: str
    display_name: str | None = None
    context_window: int | None = None
    capabilities: frozenset[str] = frozenset(
        {
            "chat",
        }
    )
    loaded: bool | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        model_id = _clean_text(
            self.model_id,
            field_name="model_id",
        )
        provider = _clean_text(
            self.provider,
            field_name="provider",
        )

        if (
            self.context_window is not None
            and self.context_window < 1
        ):
            raise LLMResponseError(
                "context_window deve ser maior ou igual a 1."
            )

        capabilities = frozenset(
            _clean_text(
                item,
                field_name="capability",
            )
            for item in self.capabilities
        )

        metadata = _json_safe(
            self.metadata
        )

        if not isinstance(
            metadata,
            dict,
        ):
            raise LLMResponseError(
                "metadata do modelo deve ser um objeto."
            )

        object.__setattr__(
            self,
            "model_id",
            model_id,
        )
        object.__setattr__(
            self,
            "provider",
            provider,
        )
        object.__setattr__(
            self,
            "capabilities",
            capabilities,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "display_name": self.display_name,
            "context_window": self.context_window,
            "capabilities": sorted(
                self.capabilities
            ),
            "loaded": self.loaded,
            "metadata": _json_safe(
                self.metadata
            ),
        }


@dataclass(frozen=True, slots=True)
class ProviderHealth:
    provider: str
    state: ProviderState
    message: str
    checked_at: str = field(
        default_factory=_utc_now
    )
    latency_seconds: float | None = None
    available_models: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        provider = _clean_text(
            self.provider,
            field_name="provider",
        )

        try:
            state = ProviderState(
                self.state
            )

        except ValueError as error:
            raise LLMResponseError(
                "Estado de provedor inválido."
            ) from error

        message = _clean_text(
            self.message,
            field_name="message",
        )

        if (
            self.latency_seconds is not None
            and self.latency_seconds < 0
        ):
            raise LLMResponseError(
                "latency_seconds não pode ser negativo."
            )

        available_models = tuple(
            _clean_text(
                item,
                field_name="available_model",
            )
            for item in self.available_models
        )

        metadata = _json_safe(
            self.metadata
        )

        if not isinstance(
            metadata,
            dict,
        ):
            raise LLMResponseError(
                "metadata do health check deve ser um objeto."
            )

        object.__setattr__(
            self,
            "provider",
            provider,
        )
        object.__setattr__(
            self,
            "state",
            state,
        )
        object.__setattr__(
            self,
            "message",
            message,
        )
        object.__setattr__(
            self,
            "available_models",
            available_models,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    @property
    def available(
        self,
    ) -> bool:
        return self.state in {
            ProviderState.ONLINE,
            ProviderState.DEGRADED,
        }

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "state": self.state.value,
            "message": self.message,
            "checked_at": self.checked_at,
            "latency_seconds": self.latency_seconds,
            "available_models": list(
                self.available_models
            ),
            "metadata": _json_safe(
                self.metadata
            ),
        }


class LLMProvider(ABC):
    """
    Interface comum dos provedores do Alfred.

    Implementações concretas sobrescrevem generate(), list_models() e
    health_check(). O método chat() retorna somente texto e mantém
    compatibilidade com componentes antigos que esperam chat(messages) -> str.
    """

    def __init__(
        self,
        *,
        name: str,
        kind: ProviderKind,
        base_url: str,
        default_model: str,
        default_timeout_seconds: float = 120.0,
    ) -> None:
        self.name = _clean_text(
            name,
            field_name="name",
        )

        try:
            self.kind = ProviderKind(
                kind
            )

        except ValueError as error:
            raise LLMConfigurationError(
                "Tipo de provedor inválido."
            ) from error

        self.base_url = _clean_text(
            base_url,
            field_name="base_url",
        ).rstrip(
            "/"
        )
        self.default_model = _clean_text(
            default_model,
            field_name="default_model",
        )

        if default_timeout_seconds <= 0:
            raise LLMConfigurationError(
                "default_timeout_seconds deve ser maior que zero."
            )

        self.default_timeout_seconds = float(
            default_timeout_seconds
        )
        self._closed = False

    def _ensure_open(
        self,
    ) -> None:
        if self._closed:
            raise LLMProviderError(
                f"O provedor '{self.name}' está fechado."
            )

    def resolve_model(
        self,
        requested_model: str | None,
    ) -> str:
        return (
            _clean_text(
                requested_model,
                field_name="model",
            )
            if requested_model is not None
            else self.default_model
        )

    @abstractmethod
    def generate(
        self,
        request: ChatRequest,
    ) -> ChatResponse:
        """Executa uma requisição completa de chat."""

    @abstractmethod
    def list_models(
        self,
    ) -> tuple[ModelInfo, ...]:
        """Lista os modelos disponíveis no servidor."""

    @abstractmethod
    def health_check(
        self,
    ) -> ProviderHealth:
        """Verifica a disponibilidade atual do provedor."""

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
        self._ensure_open()

        request = ChatRequest.from_messages(
            messages,
            model=model,
            options=options,
            request_id=request_id,
            metadata=metadata,
        )

        return self.generate(
            request
        )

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
        stop: Iterable[str] = (),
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

    def complete_text(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        options: GenerationOptions | None = None,
    ) -> ChatResponse:
        messages: list[
            LLMMessage
        ] = []

        if (
            system_prompt is not None
            and system_prompt.strip()
        ):
            messages.append(
                LLMMessage(
                    role=MessageRole.SYSTEM,
                    content=system_prompt,
                )
            )

        messages.append(
            LLMMessage(
                role=MessageRole.USER,
                content=_clean_text(
                    prompt,
                    field_name="prompt",
                ),
            )
        )

        return self.chat_response(
            messages,
            model=model,
            options=options,
        )

    def supports_model(
        self,
        model: str,
    ) -> bool:
        model = _clean_text(
            model,
            field_name="model",
        )

        try:
            return any(
                item.model_id == model
                for item in self.list_models()
            )

        except LLMProviderError:
            return False

    def measured_health_check(
        self,
    ) -> ProviderHealth:
        started = time.perf_counter()

        health = self.health_check()

        if health.latency_seconds is not None:
            return health

        elapsed = max(
            0.0,
            time.perf_counter()
            - started,
        )

        return ProviderHealth(
            provider=health.provider,
            state=health.state,
            message=health.message,
            checked_at=health.checked_at,
            latency_seconds=elapsed,
            available_models=health.available_models,
            metadata=health.metadata,
        )

    def close(
        self,
    ) -> None:
        self._closed = True

    def __enter__(
        self,
    ) -> LLMProvider:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()