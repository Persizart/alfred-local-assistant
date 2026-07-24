from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable


def _normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or ""))
    text = "".join(
        character
        for character in text
        if not unicodedata.combining(character)
    )
    text = text.casefold()
    text = re.sub(r"[^\w\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True, slots=True)
class WakeWordMatch:
    detected: bool
    wake_word: str | None
    original_text: str
    normalized_text: str
    command_text: str

    def to_dict(self) -> dict[str, object]:
        return {
            "detected": self.detected,
            "wake_word": self.wake_word,
            "original_text": self.original_text,
            "normalized_text": self.normalized_text,
            "command_text": self.command_text,
        }


class WakeWordDetector:
    """
    Detecta a palavra de ativação dentro de uma transcrição local.

    A detecção é textual: o áudio continua sendo processado pelo Whisper local.
    """

    def __init__(
        self,
        wake_words: Iterable[str] = (
            "alfred",
            "alfréd",
            "alfrédi",
        ),
    ) -> None:
        normalized = tuple(
            dict.fromkeys(
                _normalize_text(item)
                for item in wake_words
                if _normalize_text(item)
            )
        )

        if not normalized:
            raise ValueError(
                "Ao menos uma palavra de ativação deve ser configurada."
            )

        self.wake_words = normalized
        escaped = "|".join(
            re.escape(item)
            for item in sorted(
                normalized,
                key=len,
                reverse=True,
            )
        )
        self._pattern = re.compile(
            rf"(?<!\w)(?P<wake>{escaped})(?!\w)",
            re.IGNORECASE,
        )

    def detect(
        self,
        text: str,
    ) -> WakeWordMatch:
        original = str(text or "").strip()
        normalized = _normalize_text(original)
        match = self._pattern.search(normalized)

        if match is None:
            return WakeWordMatch(
                detected=False,
                wake_word=None,
                original_text=original,
                normalized_text=normalized,
                command_text="",
            )

        command = (
            normalized[: match.start()]
            + " "
            + normalized[match.end() :]
        )
        command = re.sub(r"\s+", " ", command).strip(" ,-:;")

        return WakeWordMatch(
            detected=True,
            wake_word=match.group("wake"),
            original_text=original,
            normalized_text=normalized,
            command_text=command,
        )
