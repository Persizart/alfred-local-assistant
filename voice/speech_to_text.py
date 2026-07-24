from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from voice.models import TranscriptionResult


class SpeechToText(ABC):
    """Interface comum para mecanismos de reconhecimento de voz."""

    @abstractmethod
    def transcribe(self, audio: str | Path | Any) -> TranscriptionResult:
        """Transcreve um caminho de áudio ou um array mono float32."""

    def preload(self) -> None:
        """Carrega o modelo antecipadamente, quando suportado."""

    def close(self) -> None:
        """Libera recursos mantidos pelo mecanismo."""
