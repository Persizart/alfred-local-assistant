from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from llm.health_check import (
    HealthCheckBatch,
    ProviderHealthChecker,
)
from llm.provider import (
    ChatRequest,
    ChatResponse,
    GenerationOptions,
    LLMConfigurationError,
    LLMMessage,
    LLMProvider,
    LLMProviderError,
    ProviderHealth,
    ProviderState,
)


class ProviderManagerError(RuntimeError):
    """Erro geral ao registrar, selecionar ou usar provedores."""


class ProviderRegistrationError(ProviderManagerError):
    """Erro ao registrar ou remover um provedor."""


class ProviderNotFoundError(ProviderManagerError):
    """O provedor solicitado não está registrado."""


class NoAvailableProviderError(ProviderManagerError):
    """Nenhum provedor disponível conseguiu atender à solicitação."""


@dataclass(frozen=True, slots=True)
class ProviderAttempt:
    provider: str
    success: bool
    error: str | None = None
    health_state: ProviderState | None = None
    model: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "success": self.success,
            "error": self.error,
            "health_state": (
                self.health_state.value
                if self.health_state is not None
                else None
            ),
            "model": self.model,
        }


@dataclass(frozen=True, slots=True)
class ManagedChatResponse:
    response: ChatResponse
    selected_provider: str
    attempts: tuple[ProviderAttempt, ...]
    fallback_used: bool

    def to_dict(
        self,
        *,
        include_raw: bool = False,
    ) -> dict[str, Any]:
        return {
            "response": self.response.to_dict(
                include_raw=include_raw
            ),
            "selected_provider": self.selected_provider,
            "attempts": [
                attempt.to_dict()
                for attempt in self.attempts
            ],
            "fallback_used": self.fallback_used,
        }


@dataclass(frozen=True, slots=True)
class ProviderManagerConfig:
    preferred_order: tuple[str, ...] = ()
    health_cache_ttl_seconds: float = 10.0
    health_workers: int = 4
    skip_known_offline: bool = True
    allow_degraded: bool = True
    refresh_health_before_fallback: bool = False

    def __post_init__(self) -> None:
        preferred_order = tuple(
            str(name).strip()
            for name in self.preferred_order
            if str(name).strip()
        )

        if len(preferred_order) != len(
            set(preferred_order)
        ):
            raise LLMConfigurationError(
                "preferred_order contém provedores duplicados."
            )

        if self.health_cache_ttl_seconds < 0:
            raise LLMConfigurationError(
                "health_cache_ttl_seconds não pode ser negativo."
            )

        if self.health_workers < 1:
            raise LLMConfigurationError(
                "health_workers deve ser maior ou igual a 1."
            )

        object.__setattr__(
            self,
            "preferred_order",
            preferred_order,
        )


class ProviderManager:
    """
    Registro central e fallback entre provedores de LLM.

    O manager:
    - mantém uma ordem de preferência;
    - consulta health checks com cache;
    - permite escolher um provedor específico;
    - tenta fallback quando o provedor preferido falha;
    - retorna o histórico das tentativas;
    - não altera prompts nem roteia tarefas por capacidade.
    """

    def __init__(
        self,
        providers: Mapping[str, LLMProvider] | None = None,
        *,
        config: ProviderManagerConfig | None = None,
    ) -> None:
        self.config = (
            config
            if config is not None
            else ProviderManagerConfig()
        )
        self._providers: dict[str, LLMProvider] = {}
        self._lock = threading.RLock()
        self.health_checker = ProviderHealthChecker(
            cache_ttl_seconds=(
                self.config.health_cache_ttl_seconds
            ),
            maximum_workers=self.config.health_workers,
        )
        self._closed = False

        if providers is not None:
            for name, provider in providers.items():
                self.register(
                    name,
                    provider,
                )

    @staticmethod
    def _normalize_name(
        name: str,
    ) -> str:
        normalized = str(name).strip()

        if not normalized:
            raise ProviderRegistrationError(
                "O nome do provedor não pode estar vazio."
            )

        return normalized

    def _ensure_open(self) -> None:
        if self._closed:
            raise ProviderManagerError(
                "O ProviderManager está fechado."
            )

    def register(
        self,
        name: str,
        provider: LLMProvider,
        *,
        replace: bool = False,
    ) -> None:
        self._ensure_open()
        name = self._normalize_name(name)

        if not isinstance(
            provider,
            LLMProvider,
        ):
            raise ProviderRegistrationError(
                "provider deve implementar LLMProvider."
            )

        with self._lock:
            if (
                name in self._providers
                and not replace
            ):
                raise ProviderRegistrationError(
                    f"O provedor '{name}' já está registrado."
                )

            previous = self._providers.get(name)
            self._providers[name] = provider

            try:
                self.health_checker.register(
                    name,
                    provider,
                    replace=replace,
                )

            except Exception:
                if previous is None:
                    self._providers.pop(
                        name,
                        None,
                    )
                else:
                    self._providers[name] = previous

                raise

    def unregister(
        self,
        name: str,
        *,
        close_provider: bool = False,
    ) -> LLMProvider:
        self._ensure_open()
        name = self._normalize_name(name)

        with self._lock:
            try:
                provider = self._providers.pop(name)

            except KeyError as exc:
                raise ProviderNotFoundError(
                    f"O provedor '{name}' não está registrado."
                ) from exc

            self.health_checker.unregister(name)

        if close_provider:
            provider.close()

        return provider

    def get(
        self,
        name: str,
    ) -> LLMProvider:
        self._ensure_open()
        name = self._normalize_name(name)

        with self._lock:
            try:
                return self._providers[name]

            except KeyError as exc:
                raise ProviderNotFoundError(
                    f"O provedor '{name}' não está registrado."
                ) from exc

    def names(self) -> tuple[str, ...]:
        self._ensure_open()

        with self._lock:
            registered = tuple(
                self._providers
            )

        preferred = [
            name
            for name in self.config.preferred_order
            if name in registered
        ]
        remaining = sorted(
            name
            for name in registered
            if name not in preferred
        )

        return tuple(
            preferred + remaining
        )

    def set_preferred_order(
        self,
        names: Iterable[str],
    ) -> None:
        self._ensure_open()

        normalized = tuple(
            self._normalize_name(name)
            for name in names
        )

        if len(normalized) != len(
            set(normalized)
        ):
            raise ProviderManagerError(
                "A ordem contém provedores duplicados."
            )

        unknown = [
            name
            for name in normalized
            if name not in self._providers
        ]

        if unknown:
            raise ProviderNotFoundError(
                "Provedores não registrados: "
                + ", ".join(unknown)
            )

        self.config = ProviderManagerConfig(
            preferred_order=normalized,
            health_cache_ttl_seconds=(
                self.config.health_cache_ttl_seconds
            ),
            health_workers=self.config.health_workers,
            skip_known_offline=self.config.skip_known_offline,
            allow_degraded=self.config.allow_degraded,
            refresh_health_before_fallback=(
                self.config.refresh_health_before_fallback
            ),
        )

    def health_check(
        self,
        provider_name: str,
        *,
        force: bool = False,
    ) -> ProviderHealth:
        self._ensure_open()

        return self.health_checker.check(
            provider_name,
            force=force,
        )

    def health_check_all(
        self,
        *,
        force: bool = False,
        parallel: bool = True,
    ) -> HealthCheckBatch:
        self._ensure_open()

        return self.health_checker.check_all(
            self.names(),
            force=force,
            parallel=parallel,
        )

    def _health_allows_attempt(
        self,
        health: ProviderHealth,
    ) -> bool:
        if health.state == ProviderState.ONLINE:
            return True

        if (
            health.state == ProviderState.DEGRADED
            and self.config.allow_degraded
        ):
            return True

        if health.state == ProviderState.UNKNOWN:
            return True

        return not self.config.skip_known_offline

    def _candidate_names(
        self,
        *,
        provider_name: str | None,
        fallback: bool,
    ) -> tuple[str, ...]:
        ordered = self.names()

        if provider_name is None:
            return ordered

        preferred = self._normalize_name(
            provider_name
        )

        if preferred not in self._providers:
            raise ProviderNotFoundError(
                f"O provedor '{preferred}' não está registrado."
            )

        if not fallback:
            return (
                preferred,
            )

        return (
            preferred,
            *(
                name
                for name in ordered
                if name != preferred
            ),
        )

    def generate(
        self,
        chat_request: ChatRequest,
        *,
        provider_name: str | None = None,
        fallback: bool = True,
        require_healthy: bool = False,
    ) -> ManagedChatResponse:
        self._ensure_open()

        if not isinstance(
            chat_request,
            ChatRequest,
        ):
            raise LLMConfigurationError(
                "chat_request deve ser uma instância de ChatRequest."
            )

        candidates = self._candidate_names(
            provider_name=provider_name,
            fallback=fallback,
        )

        if not candidates:
            raise NoAvailableProviderError(
                "Nenhum provedor está registrado."
            )

        attempts: list[ProviderAttempt] = []
        last_error: Exception | None = None

        for index, name in enumerate(candidates):
            provider = self.get(name)
            health: ProviderHealth | None = None

            if (
                require_healthy
                or index > 0
                or self.config.skip_known_offline
            ):
                force_health = (
                    index > 0
                    and self.config.refresh_health_before_fallback
                )
                health = self.health_checker.check(
                    name,
                    force=force_health,
                )

                if not self._health_allows_attempt(
                    health
                ):
                    attempts.append(
                        ProviderAttempt(
                            provider=name,
                            success=False,
                            error=(
                                "Provedor ignorado pelo health check: "
                                f"{health.message}"
                            ),
                            health_state=health.state,
                            model=chat_request.model,
                        )
                    )
                    continue

            try:
                response = provider.generate(
                    chat_request
                )

            except LLMProviderError as exc:
                last_error = exc
                attempts.append(
                    ProviderAttempt(
                        provider=name,
                        success=False,
                        error=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                        health_state=(
                            health.state
                            if health is not None
                            else None
                        ),
                        model=chat_request.model,
                    )
                )

                self.health_checker.clear_cache(name)

                if not fallback:
                    break

                continue

            except Exception as exc:
                last_error = exc
                attempts.append(
                    ProviderAttempt(
                        provider=name,
                        success=False,
                        error=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                        health_state=(
                            health.state
                            if health is not None
                            else None
                        ),
                        model=chat_request.model,
                    )
                )

                self.health_checker.clear_cache(name)

                if not fallback:
                    break

                continue

            attempts.append(
                ProviderAttempt(
                    provider=name,
                    success=True,
                    health_state=(
                        health.state
                        if health is not None
                        else None
                    ),
                    model=response.model,
                )
            )

            return ManagedChatResponse(
                response=response,
                selected_provider=name,
                attempts=tuple(attempts),
                fallback_used=(
                    len(attempts) > 1
                    or (
                        provider_name is not None
                        and name != provider_name
                    )
                ),
            )

        detail = "; ".join(
            (
                f"{attempt.provider}: "
                f"{attempt.error or 'falha desconhecida'}"
            )
            for attempt in attempts
        )

        message = (
            "Nenhum provedor conseguiu atender à requisição."
        )

        if detail:
            message = f"{message} Tentativas: {detail}"

        raise NoAvailableProviderError(
            message
        ) from last_error

    def chat_response(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        provider_name: str | None = None,
        model: str | None = None,
        options: GenerationOptions | None = None,
        fallback: bool = True,
        require_healthy: bool = False,
        request_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ManagedChatResponse:
        request = ChatRequest.from_messages(
            messages,
            model=model,
            options=options,
            request_id=request_id,
            metadata=metadata,
        )

        return self.generate(
            request,
            provider_name=provider_name,
            fallback=fallback,
            require_healthy=require_healthy,
        )

    def chat(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        provider_name: str | None = None,
        model: str | None = None,
        options: GenerationOptions | None = None,
        fallback: bool = True,
        require_healthy: bool = False,
    ) -> str:
        return self.chat_response(
            messages,
            provider_name=provider_name,
            model=model,
            options=options,
            fallback=fallback,
            require_healthy=require_healthy,
        ).response.content

    def status_report(
        self,
        *,
        force_health: bool = False,
    ) -> str:
        self._ensure_open()

        if not self._providers:
            return "Nenhum provedor de LLM registrado."

        batch = self.health_check_all(
            force=force_health,
        )
        order = ", ".join(
            self.names()
        )

        return (
            f"Ordem de provedores: {order}\n"
            f"{batch.format_report()}"
        )

    def close(
        self,
        *,
        close_providers: bool = True,
    ) -> None:
        if self._closed:
            return

        if close_providers:
            with self._lock:
                providers = tuple(
                    self._providers.values()
                )

            for provider in providers:
                try:
                    provider.close()

                except Exception:
                    pass

        self._closed = True

    def __enter__(
        self,
    ) -> ProviderManager:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()