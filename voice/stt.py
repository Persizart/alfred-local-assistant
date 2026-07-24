from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from voice.errors import (
    SpeechToTextError,
    VoiceDependencyError,
)
from voice.models import (
    STTConfig,
    TranscriptionResult,
    TranscriptionSegment,
)
from voice.speech_to_text import SpeechToText


class FasterWhisperSTT(SpeechToText):
    """Reconhecimento local usando faster-whisper em CPU int8."""

    def __init__(self, config: STTConfig | None = None) -> None:
        self.config = config or STTConfig()
        self._model: Any | None = None
        self._load_lock = threading.RLock()
        self._transcribe_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def preload(self) -> None:
        self._get_model()

    def _get_model(self) -> Any:
        with self._load_lock:
            if self._model is not None:
                return self._model

            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise VoiceDependencyError(
                    "Instale faster-whisper para usar o reconhecimento de voz."
                ) from error

            config = self.config
            options: dict[str, Any] = {
                "device": config.device,
                "compute_type": config.compute_type,
            }
            if config.cpu_threads > 0:
                options["cpu_threads"] = config.cpu_threads
            if config.download_root is not None:
                options["download_root"] = str(config.download_root)

            try:
                self._model = WhisperModel(
                    config.model_name,
                    **options,
                )
            except Exception as error:
                raise SpeechToTextError(
                    "Não foi possível carregar o modelo "
                    f"'{config.model_name}': {error}"
                ) from error

            return self._model

    def transcribe(self, audio: str | Path | Any) -> TranscriptionResult:
        model = self._get_model()
        source = self._prepare_audio(audio)
        config = self.config

        try:
            with self._transcribe_lock:
                raw_segments, info = model.transcribe(
                    source,
                    language=config.language,
                    beam_size=config.beam_size,
                    vad_filter=config.vad_filter,
                    condition_on_previous_text=False,
                    word_timestamps=False,
                )
                segments = tuple(
                    TranscriptionSegment(
                        start_seconds=float(segment.start),
                        end_seconds=float(segment.end),
                        text=str(segment.text).strip(),
                    )
                    for segment in raw_segments
                    if str(segment.text).strip()
                )
        except Exception as error:
            raise SpeechToTextError(
                f"Falha na transcrição: {error}"
            ) from error

        text = " ".join(segment.text for segment in segments).strip()
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        if duration <= 0 and segments:
            duration = segments[-1].end_seconds

        probability_value = getattr(info, "language_probability", None)
        probability = (
            float(probability_value)
            if probability_value is not None
            else None
        )
        language_value = getattr(info, "language", config.language)

        return TranscriptionResult(
            text=text,
            language=(
                str(language_value)
                if language_value is not None
                else None
            ),
            language_probability=probability,
            duration_seconds=duration,
            segments=segments,
        )

    @staticmethod
    def _prepare_audio(audio: str | Path | Any) -> str | Any:
        if isinstance(audio, (str, Path)):
            path = Path(audio).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Áudio não encontrado: {path}")
            return str(path)

        try:
            import numpy as np
        except ImportError as error:
            raise VoiceDependencyError(
                "Instale numpy para transcrever áudio em memória."
            ) from error

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            raise SpeechToTextError("O áudio recebido está vazio.")
        return samples

    def close(self) -> None:
        with self._load_lock:
            self._model = None