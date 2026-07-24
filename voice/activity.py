from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class SpeechActivityConfig:
    threshold: float = 0.025
    active_blocks_required: int = 3
    release_blocks_required: int = 2

    def __post_init__(self) -> None:
        if self.threshold < 0:
            raise ValueError("threshold não pode ser negativo.")
        if self.active_blocks_required < 1:
            raise ValueError(
                "active_blocks_required deve ser maior ou igual a 1."
            )
        if self.release_blocks_required < 1:
            raise ValueError(
                "release_blocks_required deve ser maior ou igual a 1."
            )


class SpeechActivityDetector:
    """Detector RMS simples e local, sem enviar áudio pela rede."""

    def __init__(
        self,
        config: SpeechActivityConfig | None = None,
    ) -> None:
        self.config = config or SpeechActivityConfig()
        self._active_blocks = 0
        self._silent_blocks = 0
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def reset(self) -> None:
        self._active_blocks = 0
        self._silent_blocks = 0
        self._active = False

    @staticmethod
    def rms(
        audio_block: Any,
    ) -> float:
        try:
            import numpy as np
        except ImportError as error:
            raise RuntimeError(
                "numpy é necessário para detectar atividade de voz."
            ) from error

        block = np.asarray(
            audio_block,
            dtype=np.float32,
        ).reshape(-1)

        if block.size == 0:
            return 0.0

        return float(
            np.sqrt(
                np.mean(
                    np.square(block)
                )
            )
        )

    def update(
        self,
        audio_block: Any,
    ) -> bool:
        level = self.rms(audio_block)

        if level >= self.config.threshold:
            self._active_blocks += 1
            self._silent_blocks = 0

            if (
                self._active_blocks
                >= self.config.active_blocks_required
            ):
                self._active = True

        else:
            self._silent_blocks += 1
            self._active_blocks = 0

            if (
                self._silent_blocks
                >= self.config.release_blocks_required
            ):
                self._active = False

        return self._active
