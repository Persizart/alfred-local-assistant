from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import StrEnum
from typing import Callable

from voice.barge_in import (
    BargeInConfig,
    BargeInMonitor,
)
from voice.errors import (
    AudioCaptureError,
    VoiceControllerError,
)
from voice.models import (
    TranscriptionResult,
    VoiceTurnResult,
)
from voice.service import VoiceService
from voice.wake_word import (
    WakeWordDetector,
    WakeWordMatch,
)


class ContinuousVoiceState(StrEnum):
    STOPPED = "stopped"
    STARTING = "starting"
    WAITING_WAKE_WORD = "waiting_wake_word"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    PAUSED = "paused"
    STOPPING = "stopping"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ContinuousVoiceConfig:
    require_wake_word: bool = True
    active_window_seconds: float = 30.0
    idle_retry_seconds: float = 0.20
    speak_responses: bool = True
    barge_in_enabled: bool = True
    stop_phrases: tuple[str, ...] = (
        "parar conversa",
        "encerrar conversa",
        "pode parar",
        "até logo alfred",
        "ate logo alfred",
    )

    def __post_init__(self) -> None:
        if self.active_window_seconds < 0:
            raise ValueError(
                "active_window_seconds não pode ser negativo."
            )
        if self.idle_retry_seconds < 0:
            raise ValueError(
                "idle_retry_seconds não pode ser negativo."
            )
        normalized = tuple(
            phrase.strip().casefold()
            for phrase in self.stop_phrases
            if phrase.strip()
        )
        object.__setattr__(
            self,
            "stop_phrases",
            normalized,
        )


StateCallback = Callable[[ContinuousVoiceState], None]
TranscriptionCallback = Callable[[TranscriptionResult], None]
ResultCallback = Callable[[VoiceTurnResult], None]
ErrorCallback = Callable[[Exception], None]


class ContinuousVoiceController:
    """
    Conversação contínua local com wake word e barge-in.

    Fluxo:
    - aguarda "Alfred";
    - aceita comando na mesma frase ou em uma fala seguinte;
    - mantém uma janela de conversa sem exigir wake word;
    - interrompe a fala do TTS quando o usuário começa a falar.
    """

    def __init__(
        self,
        service: VoiceService,
        handler: Callable[[str], str],
        *,
        config: ContinuousVoiceConfig | None = None,
        wake_word_detector: WakeWordDetector | None = None,
        barge_in_config: BargeInConfig | None = None,
        on_state: StateCallback | None = None,
        on_transcription: TranscriptionCallback | None = None,
        on_result: ResultCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        if not callable(handler):
            raise TypeError("handler deve ser chamável.")

        self.service = service
        self.handler = handler
        self.config = config or ContinuousVoiceConfig()
        self.wake_word_detector = (
            wake_word_detector
            or WakeWordDetector()
        )
        self.barge_in = BargeInMonitor(
            barge_in_config
        )
        self.on_state = on_state
        self.on_transcription = on_transcription
        self.on_result = on_result
        self.on_error = on_error

        self._state = ContinuousVoiceState.STOPPED
        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._active_until = 0.0
        self._interrupted = threading.Event()

    @property
    def state(self) -> ContinuousVoiceState:
        with self._state_lock:
            return self._state

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def conversation_active(self) -> bool:
        return time.monotonic() < self._active_until

    def _set_state(
        self,
        state: ContinuousVoiceState,
    ) -> None:
        with self._state_lock:
            self._state = state

        callback = self.on_state
        if callback is not None:
            try:
                callback(state)
            except Exception:
                pass

    def start(self) -> None:
        with self._state_lock:
            if self.running:
                return

            self._stop_event.clear()
            self._pause_event.clear()
            self._interrupted.clear()
            self._state = ContinuousVoiceState.STARTING
            self._thread = threading.Thread(
                target=self._run_loop,
                name="alfred-continuous-voice",
                daemon=True,
            )
            self._thread.start()

    def pause(self) -> None:
        if not self.running:
            return

        self._pause_event.set()
        self.service.stop_speaking()
        self.barge_in.stop()
        self._set_state(
            ContinuousVoiceState.PAUSED
        )

    def resume(self) -> None:
        if not self.running:
            return

        self._pause_event.clear()
        self._set_state(
            ContinuousVoiceState.WAITING_WAKE_WORD
        )

    def stop(
        self,
        *,
        wait: bool = True,
        timeout_seconds: float = 5.0,
    ) -> None:
        self._set_state(
            ContinuousVoiceState.STOPPING
        )
        self._stop_event.set()
        self._pause_event.clear()
        self.barge_in.stop()
        self.service.stop_speaking()

        thread = self._thread
        if (
            wait
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(
                timeout=max(0.0, timeout_seconds)
            )

        if not self.running:
            self._thread = None
            self._set_state(
                ContinuousVoiceState.STOPPED
            )

    def activate_conversation(self) -> None:
        self._active_until = (
            time.monotonic()
            + self.config.active_window_seconds
        )

    def deactivate_conversation(self) -> None:
        self._active_until = 0.0

    def _is_stop_phrase(
        self,
        text: str,
    ) -> bool:
        normalized = str(text or "").strip().casefold()
        return any(
            phrase in normalized
            for phrase in self.config.stop_phrases
        )

    def _resolve_command(
        self,
        transcription: TranscriptionResult,
    ) -> tuple[str | None, WakeWordMatch]:
        match = self.wake_word_detector.detect(
            transcription.text
        )

        if self._is_stop_phrase(
            transcription.text
        ):
            self.deactivate_conversation()
            return None, match

        wake_required = (
            self.config.require_wake_word
            and not self.conversation_active
        )

        if wake_required and not match.detected:
            return None, match

        if match.detected:
            self.activate_conversation()
            command = match.command_text
        else:
            command = transcription.text.strip()

        if not command:
            # A pessoa disse apenas "Alfred"; o próximo turno será aceito.
            self.activate_conversation()
            return None, match

        return command, match

    def _notify_transcription(
        self,
        transcription: TranscriptionResult,
    ) -> None:
        callback = self.on_transcription
        if callback is not None:
            try:
                callback(transcription)
            except Exception:
                pass

    def _notify_result(
        self,
        result: VoiceTurnResult,
    ) -> None:
        callback = self.on_result
        if callback is not None:
            try:
                callback(result)
            except Exception:
                pass

    def _notify_error(
        self,
        error: Exception,
    ) -> None:
        callback = self.on_error
        if callback is not None:
            try:
                callback(error)
            except Exception:
                pass

    def _interrupt_speech(self) -> None:
        self._interrupted.set()
        self.service.stop_speaking()

    def _speak(
        self,
        response: str,
    ) -> bool:
        if not response or not self.config.speak_responses:
            return False

        self._interrupted.clear()
        monitor_started = False

        try:
            if (
                self.config.barge_in_enabled
                and self.barge_in.config.enabled
            ):
                self.barge_in.start(
                    self._interrupt_speech
                )
                monitor_started = True

            self._set_state(
                ContinuousVoiceState.SPEAKING
            )
            self.service.speak(
                response
            )

        finally:
            if monitor_started:
                self.barge_in.stop()

        interrupted = self._interrupted.is_set()

        if interrupted:
            self._set_state(
                ContinuousVoiceState.INTERRUPTED
            )
            self.activate_conversation()

        return interrupted

    def run_turn(self) -> VoiceTurnResult | None:
        self._set_state(
            (
                ContinuousVoiceState.LISTENING
                if self.conversation_active
                else ContinuousVoiceState.WAITING_WAKE_WORD
            )
        )
        transcription = self.service.listen_once()
        self._notify_transcription(
            transcription
        )
        command, _ = self._resolve_command(
            transcription
        )

        if command is None:
            return None

        self.activate_conversation()
        self._set_state(
            ContinuousVoiceState.THINKING
        )
        response = str(
            self.handler(command)
        ).strip()
        result = VoiceTurnResult(
            transcription=transcription,
            response=response,
        )
        self._notify_result(
            result
        )
        self._speak(
            response
        )
        self.activate_conversation()
        return result

    def _run_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    self._stop_event.wait(0.10)
                    continue

                try:
                    self.run_turn()

                except (
                    AudioCaptureError,
                    VoiceControllerError,
                ):
                    self._stop_event.wait(
                        self.config.idle_retry_seconds
                    )

                except Exception as error:
                    if self._stop_event.is_set():
                        break

                    self._set_state(
                        ContinuousVoiceState.ERROR
                    )
                    self._notify_error(
                        error
                    )
                    self._stop_event.wait(
                        self.config.idle_retry_seconds
                    )

        finally:
            self.barge_in.stop()
            self._thread = None
            self._set_state(
                ContinuousVoiceState.STOPPED
            )

    def close(self) -> None:
        self.stop()
