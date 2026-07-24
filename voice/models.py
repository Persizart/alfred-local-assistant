from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class AudioConfig:
    sample_rate: int = 16_000
    channels: int = 1
    dtype: str = "float32"
    block_seconds: float = 0.10
    silence_threshold: float = 0.015
    minimum_speech_seconds: float = 0.35
    end_silence_seconds: float = 1.00
    maximum_record_seconds: float = 20.0
    input_device: int | str | None = None
    output_device: int | str | None = None

    def __post_init__(self) -> None:
        if self.sample_rate < 8_000:
            raise ValueError("sample_rate deve ser maior ou igual a 8000.")
        if self.channels not in {1, 2}:
            raise ValueError("channels deve ser 1 ou 2.")
        if self.dtype != "float32":
            raise ValueError("Voice v1 usa dtype='float32'.")
        if self.block_seconds <= 0:
            raise ValueError("block_seconds deve ser positivo.")
        if self.silence_threshold < 0:
            raise ValueError("silence_threshold não pode ser negativo.")
        if self.minimum_speech_seconds <= 0:
            raise ValueError("minimum_speech_seconds deve ser positivo.")
        if self.end_silence_seconds <= 0:
            raise ValueError("end_silence_seconds deve ser positivo.")
        if self.maximum_record_seconds <= self.minimum_speech_seconds:
            raise ValueError(
                "maximum_record_seconds deve ser maior que "
                "minimum_speech_seconds."
            )


@dataclass(frozen=True, slots=True)
class STTConfig:
    model_name: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str | None = "pt"
    beam_size: int = 5
    vad_filter: bool = True
    cpu_threads: int = 4
    download_root: Path | None = None

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name não pode ficar vazio.")
        if not self.device.strip():
            raise ValueError("device não pode ficar vazio.")
        if not self.compute_type.strip():
            raise ValueError("compute_type não pode ficar vazio.")
        if self.beam_size < 1:
            raise ValueError("beam_size deve ser maior ou igual a 1.")
        if self.cpu_threads < 0:
            raise ValueError("cpu_threads não pode ser negativo.")


@dataclass(frozen=True, slots=True)
class TTSConfig:
    lang_code: str = "p"
    voice: str = "pm_alex"
    speed: float = 1.0
    sample_rate: int = 24_000
    chunk_silence_seconds: float = 0.06
    output_device: int | str | None = None

    def __post_init__(self) -> None:
        if self.lang_code != "p":
            raise ValueError("Voice v1 está configurado para pt-BR: lang_code='p'.")
        if not self.voice.strip():
            raise ValueError("voice não pode ficar vazia.")
        if self.speed <= 0:
            raise ValueError("speed deve ser positivo.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate deve ser positivo.")
        if self.chunk_silence_seconds < 0:
            raise ValueError("chunk_silence_seconds não pode ser negativo.")


@dataclass(frozen=True, slots=True)
class ElevenLabsTTSConfig:
    api_key: str | None = None
    voice_id: str = ""
    model_id: str = "eleven_multilingual_v2"
    base_url: str = "https://api.elevenlabs.io"
    language_code: str = "pt"
    output_format: str = "pcm_24000"
    sample_rate: int = 24_000
    timeout_seconds: float = 60.0
    stability: float = 0.45
    similarity_boost: float = 0.78
    style: float = 0.35
    use_speaker_boost: bool = True
    speed: float = 1.0
    output_device: int | str | None = None

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id não pode ficar vazio.")
        if not self.base_url.strip():
            raise ValueError("base_url não pode ficar vazia.")
        if self.sample_rate <= 0:
            raise ValueError("sample_rate deve ser positivo.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds deve ser positivo.")
        for name, value in (
            ("stability", self.stability),
            ("similarity_boost", self.similarity_boost),
            ("style", self.style),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} deve estar entre 0 e 1.")
        if not 0.7 <= self.speed <= 1.2:
            raise ValueError("speed deve estar entre 0.7 e 1.2.")


@dataclass(frozen=True, slots=True)
class TranscriptionSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    text: str
    language: str | None
    language_probability: float | None
    duration_seconds: float
    segments: tuple[TranscriptionSegment, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    audio: Any
    sample_rate: int
    duration_seconds: float
    voice: str
    output_path: Path | None = None


@dataclass(frozen=True, slots=True)
class VoiceTurnResult:
    transcription: TranscriptionResult
    response: str
