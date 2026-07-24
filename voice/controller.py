from __future__ import annotations

import threading
from enum import StrEnum
from typing import Callable

from voice.models import VoiceTurnResult
from voice.service import VoiceService


class VoiceControllerState(StrEnum):
    STOPPED = "stopped"
    LISTENING = "listening"
    PAUSED = "paused"
    STOPPING = "stopping"


class VoiceController:
    """Executa turnos contínuos de voz em uma thread controlável."""

    def __init__(
        self,
        service: VoiceService,
        handler: Callable[[str], str],
        *,
        speak_response: bool = True,
        on_result: Callable[[VoiceTurnResult], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        self.service = service
        self.handler = handler
        self.speak_response = speak_response
        self.on_result = on_result
        self.on_error = on_error

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._state_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._state = VoiceControllerState.STOPPED

    @property
    def state(self) -> VoiceControllerState:
        with self._state_lock:
            return self._state

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    def run_once(self) -> VoiceTurnResult:
        return self.service.process_once(
            self.handler,
            speak_response=self.speak_response,
        )

    def start(self) -> None:
        with self._state_lock:
            if self.running:
                return
            self._stop_event.clear()
            self._pause_event.clear()
            self._state = VoiceControllerState.LISTENING
            self._thread = threading.Thread(
                target=self._run_loop,
                name="alfred-voice-controller",
                daemon=True,
            )
            self._thread.start()

    def pause(self) -> None:
        if not self.running:
            return
        self._pause_event.set()
        with self._state_lock:
            self._state = VoiceControllerState.PAUSED

    def resume(self) -> None:
        if not self.running:
            return
        self._pause_event.clear()
        with self._state_lock:
            self._state = VoiceControllerState.LISTENING

    def stop(self, *, wait: bool = True, timeout_seconds: float = 5.0) -> None:
        with self._state_lock:
            if not self.running:
                self._state = VoiceControllerState.STOPPED
                self._thread = None
                return
            self._state = VoiceControllerState.STOPPING

        self._stop_event.set()
        self._pause_event.clear()
        self.service.stop_speaking()

        thread = self._thread
        if (
            wait
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=max(0.0, timeout_seconds))

        with self._state_lock:
            if not self.running:
                self._state = VoiceControllerState.STOPPED
                self._thread = None

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self._stop_event.wait(0.10)
                    continue

                try:
                    result = self.run_once()
                except Exception as error:
                    if self._stop_event.is_set():
                        break
                    if self.on_error is not None:
                        self.on_error(error)
                    else:
                        self._stop_event.wait(0.25)
                    continue

                if self.on_result is not None:
                    self.on_result(result)
        finally:
            with self._state_lock:
                self._state = VoiceControllerState.STOPPED
                self._thread = None