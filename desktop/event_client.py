from __future__ import annotations

"""Cliente WebSocket do Alfred Desktop.

Mantém um canal de eventos em uma thread daemon, reconecta automaticamente e
entrega eventos ao Desktop sem tocar no Tkinter fora da thread principal.
"""

import json
import threading
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit, urlunsplit

from websockets.sync.client import connect

from desktop.api_client import API_KEY_HEADER, AlfredAPIClient


class EventConnectionState(StrEnum):
    STOPPED = "stopped"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    DISCONNECTED = "disconnected"


@dataclass(frozen=True, slots=True)
class AlfredEvent:
    event_type: str
    data: dict[str, Any]
    event_id: str | None = None
    sequence: int | None = None
    created_at: str | None = None
    request_id: str | None = None

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "AlfredEvent":
        event_type = str(payload.get("event_type", "")).strip()
        if not event_type:
            raise ValueError("Evento WebSocket sem event_type.")

        raw_data = payload.get("data", {})
        if not isinstance(raw_data, Mapping):
            raise ValueError("Evento WebSocket com data inválido.")

        raw_sequence = payload.get("sequence")
        sequence: int | None
        if raw_sequence is None:
            sequence = None
        elif isinstance(raw_sequence, bool):
            sequence = None
        else:
            try:
                sequence = int(raw_sequence)
            except (TypeError, ValueError):
                sequence = None

        def optional_text(name: str) -> str | None:
            value = payload.get(name)
            if value is None:
                return None
            text = str(value).strip()
            return text or None

        return cls(
            event_type=event_type,
            data=dict(raw_data),
            event_id=optional_text("event_id"),
            sequence=sequence,
            created_at=optional_text("created_at"),
            request_id=optional_text("request_id"),
        )


@dataclass(frozen=True, slots=True)
class AlfredEventClientConfig:
    open_timeout_seconds: float = 5.0
    receive_poll_seconds: float = 1.0
    ping_interval_seconds: float = 20.0
    ping_timeout_seconds: float = 20.0
    close_timeout_seconds: float = 3.0
    reconnect_initial_seconds: float = 1.0
    reconnect_max_seconds: float = 10.0
    max_message_bytes: int = 1_048_576

    def __post_init__(self) -> None:
        positive_fields = (
            "open_timeout_seconds",
            "receive_poll_seconds",
            "ping_interval_seconds",
            "ping_timeout_seconds",
            "close_timeout_seconds",
            "reconnect_initial_seconds",
            "reconnect_max_seconds",
        )
        for name in positive_fields:
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} deve ser maior que zero.")
        if self.max_message_bytes < 1024:
            raise ValueError("max_message_bytes deve ser maior ou igual a 1024.")
        if self.reconnect_max_seconds < self.reconnect_initial_seconds:
            raise ValueError(
                "reconnect_max_seconds não pode ser menor que "
                "reconnect_initial_seconds."
            )


def websocket_url_from_api(base_url: str) -> str:
    """Converte ``http://host/api/v1`` em ``ws://host/api/v1/events``."""

    parts = urlsplit(base_url.strip())
    if parts.scheme == "http":
        scheme = "ws"
    elif parts.scheme == "https":
        scheme = "wss"
    else:
        raise ValueError("A URL da API precisa usar HTTP ou HTTPS.")

    if not parts.netloc:
        raise ValueError("A URL da API não possui host válido.")

    path = parts.path.rstrip("/") + "/events"
    return urlunsplit((scheme, parts.netloc, path, "", ""))


EventCallback = Callable[[AlfredEvent], None]
StateCallback = Callable[[EventConnectionState], None]
ErrorCallback = Callable[[Exception], None]


class AlfredEventClient:
    """Canal WebSocket resiliente para eventos produzidos pela API local."""

    def __init__(
        self,
        api_client: AlfredAPIClient,
        *,
        config: AlfredEventClientConfig | None = None,
        on_event: EventCallback | None = None,
        on_state: StateCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        self.api_client = api_client
        self.config = config or AlfredEventClientConfig()
        self.on_event = on_event
        self.on_state = on_state
        self.on_error = on_error

        self._stop_event = threading.Event()
        self._state_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._connection: Any | None = None
        self._state = EventConnectionState.STOPPED

    @property
    def websocket_url(self) -> str:
        return websocket_url_from_api(self.api_client.base_url)

    @property
    def state(self) -> EventConnectionState:
        with self._state_lock:
            return self._state

    @property
    def running(self) -> bool:
        with self._state_lock:
            return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        with self._state_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="alfred-desktop-events",
                daemon=True,
            )
            thread = self._thread

        self._set_state(EventConnectionState.CONNECTING)
        thread.start()

    def stop(
        self,
        *,
        wait: bool = True,
        timeout_seconds: float = 4.0,
    ) -> None:
        self._stop_event.set()

        with self._state_lock:
            connection = self._connection
            thread = self._thread

        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass

        if (
            wait
            and thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            thread.join(timeout=max(0.0, timeout_seconds))

        with self._state_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None
            self._connection = None

        self._set_state(EventConnectionState.STOPPED)

    def _run(self) -> None:
        reconnect_delay = self.config.reconnect_initial_seconds
        first_attempt = True

        while not self._stop_event.is_set():
            self._set_state(
                EventConnectionState.CONNECTING
                if first_attempt
                else EventConnectionState.RECONNECTING
            )
            first_attempt = False

            try:
                api_key = self.api_client.reload_api_key()
                with connect(
                    self.websocket_url,
                    additional_headers={API_KEY_HEADER: api_key},
                    open_timeout=self.config.open_timeout_seconds,
                    ping_interval=self.config.ping_interval_seconds,
                    ping_timeout=self.config.ping_timeout_seconds,
                    close_timeout=self.config.close_timeout_seconds,
                    max_size=self.config.max_message_bytes,
                    proxy=None,
                ) as connection:
                    with self._state_lock:
                        self._connection = connection

                    self._set_state(EventConnectionState.CONNECTED)
                    reconnect_delay = self.config.reconnect_initial_seconds

                    while not self._stop_event.is_set():
                        try:
                            raw_message = connection.recv(
                                timeout=self.config.receive_poll_seconds
                            )
                        except TimeoutError:
                            continue

                        if raw_message is None:
                            break

                        event = self._decode_event(raw_message)
                        self._notify_event(event)

            except Exception as error:
                if not self._stop_event.is_set():
                    self._notify_error(error)
            finally:
                with self._state_lock:
                    self._connection = None

            if self._stop_event.is_set():
                break

            self._set_state(EventConnectionState.DISCONNECTED)
            if self._stop_event.wait(reconnect_delay):
                break
            reconnect_delay = min(
                self.config.reconnect_max_seconds,
                reconnect_delay * 2,
            )

        with self._state_lock:
            self._connection = None
            self._thread = None
        self._set_state(EventConnectionState.STOPPED)

    @staticmethod
    def _decode_event(raw_message: str | bytes) -> AlfredEvent:
        if isinstance(raw_message, bytes):
            raw_message = raw_message.decode("utf-8")

        payload = json.loads(raw_message)
        if not isinstance(payload, Mapping):
            raise ValueError("Mensagem WebSocket não é um objeto JSON.")
        return AlfredEvent.from_payload(payload)

    def _set_state(self, state: EventConnectionState) -> None:
        with self._state_lock:
            if self._state == state:
                return
            self._state = state

        callback = self.on_state
        if callback is not None:
            try:
                callback(state)
            except Exception:
                pass

    def _notify_event(self, event: AlfredEvent) -> None:
        callback = self.on_event
        if callback is not None:
            try:
                callback(event)
            except Exception:
                pass

    def _notify_error(self, error: Exception) -> None:
        callback = self.on_error
        if callback is not None:
            try:
                callback(error)
            except Exception:
                pass
