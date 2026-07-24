from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ChatRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class DesktopStatus(StrEnum):
    READY = "ready"
    WAITING_WAKE_WORD = "waiting_wake_word"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    INTERRUPTED = "interrupted"
    ERROR = "error"
    CLOSING = "closing"


STATUS_LABELS: dict[DesktopStatus, str] = {
    DesktopStatus.READY: "Pronto",
    DesktopStatus.WAITING_WAKE_WORD: 'Aguardando "Alfred"...',
    DesktopStatus.LISTENING: "Ouvindo...",
    DesktopStatus.THINKING: "Pensando...",
    DesktopStatus.SPEAKING: "Falando...",
    DesktopStatus.INTERRUPTED: "Interrompido — ouvindo...",
    DesktopStatus.ERROR: "Erro",
    DesktopStatus.CLOSING: "Encerrando...",
}


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: ChatRole
    content: str

    def __post_init__(self) -> None:
        if not self.content.strip():
            raise ValueError(
                "A mensagem não pode ficar vazia."
            )
