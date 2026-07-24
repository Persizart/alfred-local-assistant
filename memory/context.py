from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from memory.models import MemoryContextResult, MemoryKind
from memory.service import MemoryService


@dataclass(frozen=True, slots=True)
class MemoryContextConfig:
    title: str = "Memória pessoal relevante"
    priority: int = 20
    required: bool = False
    limit: int = 8
    maximum_characters: int = 2400
    subject: str = "user"


class LongTermMemoryContextProvider:
    """Converte memórias recuperadas em contexto para a LLM."""

    def __init__(
        self,
        service: MemoryService,
        *,
        config: MemoryContextConfig | None = None,
    ) -> None:
        self.service = service
        self.config = config or MemoryContextConfig()

    def retrieve(
        self,
        query: str,
        *,
        kinds: Iterable[MemoryKind] | None = None,
    ) -> MemoryContextResult:
        return self.service.build_context(
            query,
            limit=self.config.limit,
            maximum_characters=self.config.maximum_characters,
            subject=self.config.subject,
            kinds=kinds,
        )

    def build_text(
        self,
        query: str,
        *,
        kinds: Iterable[MemoryKind] | None = None,
    ) -> str:
        return self.retrieve(query, kinds=kinds).text

    def build_section(
        self,
        query: str,
        *,
        kinds: Iterable[MemoryKind] | None = None,
    ) -> Any | None:
        """
        Retorna um ContextSection do módulo LLM quando disponível.

        A importação tardia mantém a memória utilizável isoladamente.
        """
        result = self.retrieve(query, kinds=kinds)
        if not result.text:
            return None

        from llm.context_builder import ContextBuilder

        return ContextBuilder.memory_section(
            result.text,
            title=self.config.title,
            priority=self.config.priority,
            required=self.config.required,
            source="long_term_memory",
        )
