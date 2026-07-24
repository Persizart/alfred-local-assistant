from __future__ import annotations

import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from modes.models import (
    InternetCheckResult,
    InternetState,
    NetworkEndpoint,
    utc_now_iso,
)


class ConnectivityError(RuntimeError):
    """Erro ao verificar ou acompanhar a conectividade."""


@dataclass(frozen=True, slots=True)
class ConnectivityConfig:
    endpoints: tuple[NetworkEndpoint, ...] = field(
        default_factory=lambda: (
            NetworkEndpoint("1.1.1.1", 443),
            NetworkEndpoint("8.8.8.8", 53),
            NetworkEndpoint("www.microsoft.com", 443),
        )
    )
    connection_timeout_seconds: float = 1.5
    cache_ttl_seconds: float = 5.0
    monitor_interval_seconds: float = 10.0
    success_threshold: int = 1
    failure_threshold: int = 1

    def __post_init__(self) -> None:
        if not self.endpoints:
            raise ValueError("Ao menos um endpoint deve ser configurado.")

        if self.connection_timeout_seconds <= 0:
            raise ValueError(
                "connection_timeout_seconds deve ser maior que zero."
            )

        if self.cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds não pode ser negativo.")

        if self.monitor_interval_seconds < 1:
            raise ValueError(
                "monitor_interval_seconds deve ser maior ou igual a 1."
            )

        if self.success_threshold < 1:
            raise ValueError("success_threshold deve ser maior ou igual a 1.")

        if self.failure_threshold < 1:
            raise ValueError("failure_threshold deve ser maior ou igual a 1.")


ConnectivityCallback = Callable[[InternetCheckResult], None]


class InternetMonitor:
    """
    Detecta internet por conexão TCP curta, sem enviar conteúdo do usuário.

    O monitor pode trabalhar sob demanda ou em uma thread em segundo plano.
    """

    def __init__(
        self,
        config: ConnectivityConfig | None = None,
    ) -> None:
        self.config = config or ConnectivityConfig()
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._callbacks: list[ConnectivityCallback] = []
        self._last_result = InternetCheckResult(
            state=InternetState.UNKNOWN,
            checked_at=utc_now_iso(),
            latency_ms=None,
            endpoint=None,
            error=None,
            consecutive_successes=0,
            consecutive_failures=0,
            cached=False,
        )
        self._last_checked_monotonic = 0.0

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def subscribe(
        self,
        callback: ConnectivityCallback,
    ) -> None:
        if not callable(callback):
            raise TypeError("callback deve ser chamável.")

        with self._lock:
            if callback not in self._callbacks:
                self._callbacks.append(callback)

    def unsubscribe(
        self,
        callback: ConnectivityCallback,
    ) -> None:
        with self._lock:
            if callback in self._callbacks:
                self._callbacks.remove(callback)

    def _notify(
        self,
        result: InternetCheckResult,
    ) -> None:
        with self._lock:
            callbacks = tuple(self._callbacks)

        for callback in callbacks:
            try:
                callback(result)
            except Exception:
                # Um observador não pode derrubar o monitor.
                continue

    def _cached_result(self) -> InternetCheckResult:
        last = self._last_result
        return InternetCheckResult(
            state=last.state,
            checked_at=last.checked_at,
            latency_ms=last.latency_ms,
            endpoint=last.endpoint,
            error=last.error,
            consecutive_successes=last.consecutive_successes,
            consecutive_failures=last.consecutive_failures,
            cached=True,
        )

    def snapshot(self) -> InternetCheckResult:
        with self._lock:
            return self._cached_result()

    def _probe(self) -> tuple[bool, float | None, str | None, str | None]:
        errors: list[str] = []

        for endpoint in self.config.endpoints:
            started = time.perf_counter()

            try:
                with socket.create_connection(
                    (endpoint.host, endpoint.port),
                    timeout=self.config.connection_timeout_seconds,
                ):
                    latency_ms = (
                        time.perf_counter() - started
                    ) * 1000.0
                    return True, latency_ms, endpoint.label, None

            except OSError as error:
                errors.append(
                    f"{endpoint.label}: "
                    f"{type(error).__name__}: {error}"
                )

        return (
            False,
            None,
            None,
            " | ".join(errors) or "Nenhum endpoint respondeu.",
        )

    def check(
        self,
        *,
        force: bool = False,
    ) -> InternetCheckResult:
        now = time.monotonic()

        with self._lock:
            cache_age = now - self._last_checked_monotonic

            if (
                not force
                and self._last_checked_monotonic > 0
                and cache_age <= self.config.cache_ttl_seconds
            ):
                return self._cached_result()

            previous = self._last_result

        success, latency_ms, endpoint, error = self._probe()

        if success:
            consecutive_successes = previous.consecutive_successes + 1
            consecutive_failures = 0
            state = (
                InternetState.ONLINE
                if consecutive_successes >= self.config.success_threshold
                else previous.state
            )
        else:
            consecutive_successes = 0
            consecutive_failures = previous.consecutive_failures + 1
            state = (
                InternetState.OFFLINE
                if consecutive_failures >= self.config.failure_threshold
                else previous.state
            )

        result = InternetCheckResult(
            state=state,
            checked_at=utc_now_iso(),
            latency_ms=latency_ms,
            endpoint=endpoint,
            error=error,
            consecutive_successes=consecutive_successes,
            consecutive_failures=consecutive_failures,
            cached=False,
        )

        with self._lock:
            changed = result.state != self._last_result.state
            self._last_result = result
            self._last_checked_monotonic = time.monotonic()

        if changed:
            self._notify(result)

        return result

    def _monitor_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check(force=True)
            except Exception:
                # O próximo ciclo tentará novamente.
                pass

            self._stop_event.wait(
                self.config.monitor_interval_seconds
            )

    def start(self) -> None:
        with self._lock:
            if self.running:
                return

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._monitor_loop,
                name="alfred-internet-monitor",
                daemon=True,
            )
            self._thread.start()

    def stop(
        self,
        *,
        timeout_seconds: float = 3.0,
    ) -> None:
        self._stop_event.set()

        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, timeout_seconds))

        with self._lock:
            self._thread = None

    def close(self) -> None:
        self.stop()

    def __enter__(self) -> InternetMonitor:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()
