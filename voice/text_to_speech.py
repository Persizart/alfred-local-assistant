from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from voice.models import SynthesisResult


class TextToSpeech(ABC):
    """Interface comum para mecanismos de síntese de voz."""

    @abstractmethod
    def synthesize(
        self,
        text: str,
        *,
        output_path: str | Path | None = None,
    ) -> SynthesisResult:
        """Gera áudio a partir de texto."""

    @abstractmethod
    def speak(self, text: str) -> SynthesisResult:
        """Gera e reproduz o áudio."""

    def preload(self) -> None:
        """Carrega o modelo antecipadamente, quando suportado."""

    def stop(self) -> None:
        """Interrompe a reprodução atual, quando suportado."""

    def close(self) -> None:
        """Libera recursos mantidos pelo mecanismo."""
