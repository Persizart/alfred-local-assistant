from __future__ import annotations

import queue
from pathlib import Path
from typing import Any

from voice.errors import (
    AudioCaptureError,
    AudioDeviceError,
    VoiceDependencyError,
)
from voice.models import AudioConfig


class AudioRecorder:
    """Captura fala do microfone em mono float32 a 16 kHz."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        self.config = config or AudioConfig()

    @staticmethod
    def _dependencies() -> tuple[Any, Any]:
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale numpy e sounddevice para usar o microfone."
            ) from error
        return np, sd

    @classmethod
    def list_input_devices(cls) -> tuple[dict[str, Any], ...]:
        _, sd = cls._dependencies()
        try:
            devices = sd.query_devices()
        except Exception as error:
            raise AudioDeviceError(
                f"Não foi possível consultar os dispositivos: {error}"
            ) from error

        result: list[dict[str, Any]] = []
        for index, device in enumerate(devices):
            channels = int(device.get("max_input_channels", 0))
            if channels <= 0:
                continue
            result.append(
                {
                    "index": index,
                    "name": str(device.get("name", "")),
                    "max_input_channels": channels,
                    "default_samplerate": float(
                        device.get("default_samplerate", 0.0)
                    ),
                }
            )
        return tuple(result)

    def record_fixed(self, duration_seconds: float) -> Any:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds deve ser positivo.")

        np, sd = self._dependencies()
        config = self.config
        frame_count = int(round(duration_seconds * config.sample_rate))

        try:
            audio = sd.rec(
                frame_count,
                samplerate=config.sample_rate,
                channels=config.channels,
                dtype=config.dtype,
                device=config.input_device,
            )
            sd.wait()
        except Exception as error:
            raise AudioCaptureError(
                f"Falha ao gravar o microfone: {error}"
            ) from error

        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def record_until_silence(self) -> Any:
        np, sd = self._dependencies()
        config = self.config
        audio_queue: queue.Queue[Any] = queue.Queue()
        frames: list[Any] = []

        block_size = max(
            1,
            int(round(config.sample_rate * config.block_seconds)),
        )
        minimum_speech_blocks = max(
            1,
            int(round(config.minimum_speech_seconds / config.block_seconds)),
        )
        ending_silence_blocks = max(
            1,
            int(round(config.end_silence_seconds / config.block_seconds)),
        )
        maximum_blocks = max(
            minimum_speech_blocks + ending_silence_blocks,
            int(round(config.maximum_record_seconds / config.block_seconds)),
        )

        speech_started = False
        speech_blocks = 0
        silent_blocks = 0

        def callback(
            input_data: Any,
            frame_count: int,
            time_info: Any,
            status: Any,
        ) -> None:
            del frame_count, time_info
            if status:
                audio_queue.put(
                    AudioCaptureError(f"Status do dispositivo: {status}")
                )
                return
            audio_queue.put(input_data.copy())

        try:
            with sd.InputStream(
                samplerate=config.sample_rate,
                channels=config.channels,
                dtype=config.dtype,
                blocksize=block_size,
                device=config.input_device,
                callback=callback,
            ):
                for _ in range(maximum_blocks):
                    item = audio_queue.get(
                        timeout=max(1.0, config.block_seconds * 5)
                    )
                    if isinstance(item, AudioCaptureError):
                        raise item

                    frame = np.asarray(item, dtype=np.float32).reshape(-1)
                    frames.append(frame)
                    rms = float(np.sqrt(np.mean(np.square(frame))))

                    if rms >= config.silence_threshold:
                        speech_started = True
                        speech_blocks += 1
                        silent_blocks = 0
                    elif speech_started:
                        silent_blocks += 1

                    if (
                        speech_started
                        and speech_blocks >= minimum_speech_blocks
                        and silent_blocks >= ending_silence_blocks
                    ):
                        break

        except queue.Empty as error:
            raise AudioCaptureError(
                "O microfone não entregou áudio dentro do tempo esperado."
            ) from error
        except AudioCaptureError:
            raise
        except Exception as error:
            raise AudioCaptureError(
                f"Falha ao capturar áudio: {error}"
            ) from error

        if not speech_started or speech_blocks < minimum_speech_blocks:
            raise AudioCaptureError("Nenhuma fala foi detectada.")

        audio = np.concatenate(frames).astype(np.float32, copy=False)
        return self._trim_trailing_silence(audio)

    def _trim_trailing_silence(self, audio: Any) -> Any:
        np, _ = self._dependencies()
        config = self.config
        keep_seconds = min(0.20, config.end_silence_seconds)
        keep_samples = int(round(keep_seconds * config.sample_rate))
        threshold = config.silence_threshold

        active = np.flatnonzero(np.abs(audio) >= threshold)
        if active.size == 0:
            return audio

        end = min(audio.size, int(active[-1]) + keep_samples + 1)
        return audio[:end]

    def save_wav(self, audio: Any, output_path: str | Path) -> Path:
        try:
            import soundfile as sf
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale soundfile para salvar arquivos WAV."
            ) from error

        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            sf.write(
                str(path),
                audio,
                self.config.sample_rate,
                subtype="PCM_16",
            )
        except Exception as error:
            raise AudioCaptureError(
                f"Falha ao salvar o WAV: {error}"
            ) from error

        return path