from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

from voice.activity import (
    SpeechActivityConfig,
    SpeechActivityDetector,
)
from voice.errors import (
    AudioDeviceError,
    VoiceDependencyError,
)


@dataclass(frozen=True, slots=True)
class BargeInConfig:
    enabled: bool = True
    sample_rate: int = 16_000
    channels: int = 1
    block_seconds: float = 0.10
    threshold: float = 0.035
    active_blocks_required: int = 3
    grace_seconds: float = 0.65
    input_device: int | str | None = None

    def __post_init__(self) -> None:
        if self.sample_rate < 8_000:
            raise ValueError(
                "sample_rate deve ser maior ou igual a 8000."
            )
        if self.channels not in {1, 2}:
            raise ValueError("channels deve ser 1 ou 2.")
        if self.block_seconds <= 0:
            raise ValueError("block_seconds deve ser positivo.")
        if self.threshold < 0:
            raise ValueError("threshold não pode ser negativo.")
        if self.active_blocks_required < 1:
            raise ValueError(
                "active_blocks_required deve ser maior ou igual a 1."
            )
        if self.grace_seconds < 0:
            raise ValueError("grace_seconds não pode ser negativo.")


class BargeInMonitor:
    """
    Monitora fala durante a reprodução e dispara uma interrupção.

    O período de tolerância reduz falsos positivos causados pelo início do TTS.
    """

    def __init__(
        self,
        config: BargeInConfig | None = None,
    ) -> None:
        self.config = config or BargeInConfig()
        self._stop_event = threading.Event()
        self._triggered_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._callback: Callable[[], None] | None = None
        self._last_error: Exception | None = None

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def triggered(self) -> bool:
        return self._triggered_event.is_set()

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    def start(
        self,
        callback: Callable[[], None],
    ) -> None:
        if not callable(callback):
            raise TypeError("callback deve ser chamável.")

        with self._lock:
            if self.running:
                raise RuntimeError(
                    "O monitor de interrupção já está em execução."
                )

            self._callback = callback
            self._last_error = None
            self._stop_event.clear()
            self._triggered_event.clear()
            self._thread = threading.Thread(
                target=self._run,
                name="alfred-barge-in",
                daemon=True,
            )
            self._thread.start()

    def _run(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as error:
            self._last_error = VoiceDependencyError(
                "Instale sounddevice para usar interrupção por voz."
            )
            return

        config = self.config
        detector = SpeechActivityDetector(
            SpeechActivityConfig(
                threshold=config.threshold,
                active_blocks_required=(
                    config.active_blocks_required
                ),
                release_blocks_required=2,
            )
        )
        block_size = max(
            1,
            int(
                round(
                    config.sample_rate
                    * config.block_seconds
                )
            ),
        )
        started_at = time.monotonic()

        def callback(
            input_data: object,
            frame_count: int,
            time_info: object,
            status: object,
        ) -> None:
            del frame_count, time_info

            if self._stop_event.is_set():
                raise sd.CallbackStop()

            if status:
                # Avisos transitórios de áudio não encerram a sessão.
                pass

            if (
                time.monotonic() - started_at
                < config.grace_seconds
            ):
                return

            if detector.update(input_data):
                self._triggered_event.set()
                self._stop_event.set()

                action = self._callback
                if action is not None:
                    try:
                        action()
                    except Exception:
                        pass

                raise sd.CallbackStop()

        try:
            with sd.InputStream(
                samplerate=config.sample_rate,
                channels=config.channels,
                dtype="float32",
                blocksize=block_size,
                device=config.input_device,
                callback=callback,
            ):
                while not self._stop_event.wait(0.05):
                    pass

        except Exception as error:
            if not self._stop_event.is_set():
                self._last_error = AudioDeviceError(
                    "Falha ao monitorar interrupção de voz: "
                    f"{error}"
                )

        finally:
            with self._lock:
                self._thread = None

    def stop(
        self,
        *,
        wait: bool = True,
        timeout_seconds: float = 2.0,
    ) -> None:
        self._stop_event.set()
        thread = self._thread

        if (
            wait
            and thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(
                timeout=max(0.0, timeout_seconds)
            )

        with self._lock:
            if not self.running:
                self._thread = None
                self._callback = None

    def close(self) -> None:
        self.stop()
