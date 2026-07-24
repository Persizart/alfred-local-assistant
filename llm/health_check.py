from __future__ import annotations

import threading
import time
from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
    as_completed,
)
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Mapping

from llm.provider import (
    LLMProvider,
    LLMProviderError,
    ProviderHealth,
    ProviderState,
)


class HealthCheckError(RuntimeError):
    """Erro geral ao verificar a saúde dos provedores."""


class HealthCheckValidationError(HealthCheckError):
    """A configuração ou solicitação de health check é inválida."""


def _utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


def _format_datetime(
    value: datetime,
) -> str:
    return value.astimezone(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


@dataclass(frozen=True, slots=True)
class CachedProviderHealth:
    health: ProviderHealth
    cached_at: datetime
    expires_at: datetime

    @property
    def expired(
        self,
    ) -> bool:
        return _utc_now() >= self.expires_at

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "health": self.health.to_dict(),
            "cached_at": _format_datetime(
                self.cached_at
            ),
            "expires_at": _format_datetime(
                self.expires_at
            ),
            "expired": self.expired,
        }


@dataclass(frozen=True, slots=True)
class HealthCheckBatch:
    checks: tuple[ProviderHealth, ...]
    started_at: str
    finished_at: str
    duration_seconds: float
    requested_providers: tuple[str, ...]
    cache_hits: tuple[str, ...] = ()
    failures: tuple[tuple[str, str], ...] = ()
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def online_count(
        self,
    ) -> int:
        return sum(
            1
            for check in self.checks
            if check.state == ProviderState.ONLINE
        )

    @property
    def degraded_count(
        self,
    ) -> int:
        return sum(
            1
            for check in self.checks
            if check.state == ProviderState.DEGRADED
        )

    @property
    def offline_count(
        self,
    ) -> int:
        return sum(
            1
            for check in self.checks
            if check.state == ProviderState.OFFLINE
        )

    @property
    def unknown_count(
        self,
    ) -> int:
        return sum(
            1
            for check in self.checks
            if check.state == ProviderState.UNKNOWN
        )

    @property
    def any_available(
        self,
    ) -> bool:
        return any(
            check.available
            for check in self.checks
        )

    def by_provider(
        self,
    ) -> dict[str, ProviderHealth]:
        return {
            check.provider: check
            for check in self.checks
        }

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "checks": [
                check.to_dict()
                for check in self.checks
            ],
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_seconds": self.duration_seconds,
            "requested_providers": list(
                self.requested_providers
            ),
            "cache_hits": list(
                self.cache_hits
            ),
            "failures": [
                {
                    "provider": provider,
                    "error": error,
                }
                for provider, error in self.failures
            ],
            "summary": {
                "online": self.online_count,
                "degraded": self.degraded_count,
                "offline": self.offline_count,
                "unknown": self.unknown_count,
                "any_available": self.any_available,
            },
            "metadata": dict(
                self.metadata
            ),
        }

    def format_report(
        self,
    ) -> str:
        if not self.checks:
            return "Nenhum provedor foi verificado."

        lines = [
            "Health check dos provedores",
            (
                f"Online={self.online_count}; "
                f"degradados={self.degraded_count}; "
                f"offline={self.offline_count}; "
                f"desconhecidos={self.unknown_count}"
            ),
        ]

        for check in self.checks:
            latency = (
                f"{check.latency_seconds:.3f}s"
                if check.latency_seconds is not None
                else "-"
            )

            models = (
                ", ".join(
                    check.available_models
                )
                if check.available_models
                else "-"
            )

            lines.append(
                f"- {check.provider}: "
                f"estado={check.state.value}; "
                f"latência={latency}; "
                f"modelos={models}; "
                f"{check.message}"
            )

        if self.failures:
            lines.append(
                "Falhas internas:"
            )

            for provider, error in self.failures:
                lines.append(
                    f"- {provider}: {error}"
                )

        return "\n".join(
            lines
        )


class ProviderHealthChecker:
    """
    Verifica provedores individualmente ou em paralelo.

    Recursos:
    - cache temporário;
    - timeout lógico por lote;
    - execução paralela;
    - fallback para estado OFFLINE quando um provider lança erro;
    - relatórios estruturados e texto legível.

    Este módulo não inicia monitoramento em segundo plano.
    """

    def __init__(
        self,
        providers: Mapping[str, LLMProvider] | None = None,
        *,
        cache_ttl_seconds: float = 10.0,
        maximum_workers: int = 4,
    ) -> None:
        if cache_ttl_seconds < 0:
            raise HealthCheckValidationError(
                "cache_ttl_seconds não pode ser negativo."
            )

        if maximum_workers < 1:
            raise HealthCheckValidationError(
                "maximum_workers deve ser maior ou igual a 1."
            )

        self.cache_ttl_seconds = float(
            cache_ttl_seconds
        )
        self.maximum_workers = int(
            maximum_workers
        )
        self._providers: dict[
            str,
            LLMProvider,
        ] = {}
        self._cache: dict[
            str,
            CachedProviderHealth,
        ] = {}
        self._lock = threading.RLock()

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
        normalized = str(
            name
        ).strip()

        if not normalized:
            raise HealthCheckValidationError(
                "O nome do provedor não pode estar vazio."
            )

        return normalized

    def register(
        self,
        name: str,
        provider: LLMProvider,
        *,
        replace: bool = False,
    ) -> None:
        name = self._normalize_name(
            name
        )

        if not isinstance(
            provider,
            LLMProvider,
        ):
            raise HealthCheckValidationError(
                "provider deve implementar LLMProvider."
            )

        with self._lock:
            if (
                name in self._providers
                and not replace
            ):
                raise HealthCheckValidationError(
                    f"O provedor '{name}' já está registrado."
                )

            self._providers[
                name
            ] = provider
            self._cache.pop(
                name,
                None,
            )

    def unregister(
        self,
        name: str,
    ) -> LLMProvider:
        name = self._normalize_name(
            name
        )

        with self._lock:
            try:
                provider = self._providers.pop(
                    name
                )

            except KeyError as exc:
                raise HealthCheckValidationError(
                    f"O provedor '{name}' não está registrado."
                ) from exc

            self._cache.pop(
                name,
                None,
            )

        return provider

    def names(
        self,
    ) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._providers
                )
            )

    def get_provider(
        self,
        name: str,
    ) -> LLMProvider:
        name = self._normalize_name(
            name
        )

        with self._lock:
            try:
                return self._providers[
                    name
                ]

            except KeyError as exc:
                raise HealthCheckValidationError(
                    f"O provedor '{name}' não está registrado."
                ) from exc

    def clear_cache(
        self,
        provider_name: str | None = None,
    ) -> None:
        with self._lock:
            if provider_name is None:
                self._cache.clear()
                return

            normalized = self._normalize_name(
                provider_name
            )
            self._cache.pop(
                normalized,
                None,
            )

    def cached_health(
        self,
        provider_name: str,
        *,
        allow_expired: bool = False,
    ) -> ProviderHealth | None:
        provider_name = self._normalize_name(
            provider_name
        )

        with self._lock:
            cached = self._cache.get(
                provider_name
            )

        if cached is None:
            return None

        if (
            cached.expired
            and not allow_expired
        ):
            return None

        return cached.health

    def _store_cache(
        self,
        provider_name: str,
        health: ProviderHealth,
    ) -> None:
        if self.cache_ttl_seconds <= 0:
            return

        now = _utc_now()

        cached = CachedProviderHealth(
            health=health,
            cached_at=now,
            expires_at=(
                now
                + timedelta(
                    seconds=self.cache_ttl_seconds
                )
            ),
        )

        with self._lock:
            self._cache[
                provider_name
            ] = cached

    @staticmethod
    def _safe_check(
        provider_name: str,
        provider: LLMProvider,
    ) -> tuple[ProviderHealth, str | None]:
        started = time.perf_counter()

        try:
            health = provider.measured_health_check()

            if health.provider != provider_name:
                health = ProviderHealth(
                    provider=provider_name,
                    state=health.state,
                    message=health.message,
                    checked_at=health.checked_at,
                    latency_seconds=health.latency_seconds,
                    available_models=health.available_models,
                    metadata={
                        **health.metadata,
                        "reported_provider": health.provider,
                    },
                )

            return (
                health,
                None,
            )

        except LLMProviderError as exc:
            latency = max(
                0.0,
                time.perf_counter()
                - started,
            )
            error_text = (
                f"{type(exc).__name__}: {exc}"
            )

            return (
                ProviderHealth(
                    provider=provider_name,
                    state=ProviderState.OFFLINE,
                    message=str(
                        exc
                    ),
                    latency_seconds=latency,
                    metadata={
                        "error_type": type(
                            exc
                        ).__name__,
                    },
                ),
                error_text,
            )

        except Exception as exc:
            latency = max(
                0.0,
                time.perf_counter()
                - started,
            )
            error_text = (
                f"{type(exc).__name__}: {exc}"
            )

            return (
                ProviderHealth(
                    provider=provider_name,
                    state=ProviderState.UNKNOWN,
                    message=(
                        "O health check falhou com um erro inesperado."
                    ),
                    latency_seconds=latency,
                    metadata={
                        "error_type": type(
                            exc
                        ).__name__,
                        "error": str(
                            exc
                        ),
                    },
                ),
                error_text,
            )

    def check(
        self,
        provider_name: str,
        *,
        force: bool = False,
    ) -> ProviderHealth:
        provider_name = self._normalize_name(
            provider_name
        )

        if not force:
            cached = self.cached_health(
                provider_name
            )

            if cached is not None:
                return cached

        provider = self.get_provider(
            provider_name
        )

        health, _ = self._safe_check(
            provider_name,
            provider,
        )

        self._store_cache(
            provider_name,
            health,
        )

        return health

    def check_all(
        self,
        provider_names: Iterable[str] | None = None,
        *,
        force: bool = False,
        parallel: bool = True,
    ) -> HealthCheckBatch:
        started_datetime = _utc_now()
        started = time.perf_counter()

        requested_names = (
            tuple(
                dict.fromkeys(
                    self._normalize_name(
                        name
                    )
                    for name in provider_names
                )
            )
            if provider_names is not None
            else self.names()
        )

        checks: list[
            ProviderHealth
        ] = []
        failures: list[
            tuple[str, str]
        ] = []
        cache_hits: list[
            str
        ] = []
        pending: list[
            tuple[str, LLMProvider]
        ] = []

        for name in requested_names:
            provider = self.get_provider(
                name
            )

            if not force:
                cached = self.cached_health(
                    name
                )

                if cached is not None:
                    checks.append(
                        cached
                    )
                    cache_hits.append(
                        name
                    )
                    continue

            pending.append(
                (
                    name,
                    provider,
                )
            )

        if parallel and len(
            pending
        ) > 1:
            worker_count = min(
                self.maximum_workers,
                len(
                    pending
                ),
            )

            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="alfred-llm-health",
            ) as executor:
                futures: dict[
                    Future[
                        tuple[
                            ProviderHealth,
                            str | None,
                        ]
                    ],
                    str,
                ] = {
                    executor.submit(
                        self._safe_check,
                        name,
                        provider,
                    ): name
                    for name, provider in pending
                }

                for future in as_completed(
                    futures
                ):
                    name = futures[
                        future
                    ]
                    health, failure = future.result()
                    checks.append(
                        health
                    )

                    if failure is not None:
                        failures.append(
                            (
                                name,
                                failure,
                            )
                        )

                    self._store_cache(
                        name,
                        health,
                    )

        else:
            for name, provider in pending:
                health, failure = self._safe_check(
                    name,
                    provider,
                )
                checks.append(
                    health
                )

                if failure is not None:
                    failures.append(
                        (
                            name,
                            failure,
                        )
                    )

                self._store_cache(
                    name,
                    health,
                )

        order = {
            name: index
            for index, name in enumerate(
                requested_names
            )
        }
        checks.sort(
            key=lambda item: order.get(
                item.provider,
                len(
                    order
                ),
            )
        )
        failures.sort(
            key=lambda item: order.get(
                item[
                    0
                ],
                len(
                    order
                ),
            )
        )

        finished_datetime = _utc_now()
        duration = max(
            0.0,
            time.perf_counter()
            - started,
        )

        return HealthCheckBatch(
            checks=tuple(
                checks
            ),
            started_at=_format_datetime(
                started_datetime
            ),
            finished_at=_format_datetime(
                finished_datetime
            ),
            duration_seconds=duration,
            requested_providers=requested_names,
            cache_hits=tuple(
                cache_hits
            ),
            failures=tuple(
                failures
            ),
        )

    def first_available(
        self,
        preferred_order: Iterable[str] | None = None,
        *,
        force: bool = False,
    ) -> ProviderHealth | None:
        names = (
            tuple(
                preferred_order
            )
            if preferred_order is not None
            else self.names()
        )

        for name in names:
            health = self.check(
                name,
                force=force,
            )

            if health.available:
                return health

        return None

    def status_report(
        self,
        *,
        force: bool = False,
    ) -> str:
        return self.check_all(
            force=force
        ).format_report()