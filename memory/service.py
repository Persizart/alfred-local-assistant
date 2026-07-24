from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from memory.extractor import (
    ChatProvider,
    MemoryExtractor,
    MemoryExtractorConfig,
)
from memory.models import (
    MemoryContextResult,
    MemoryExtractionResult,
    MemoryKind,
    MemoryRecord,
    MemorySensitivity,
    MemoryStatus,
    MemoryWriteResult,
)
from memory.policy import MemoryPolicy, MemoryPolicyConfig
from memory.repository import MemoryRepository
from memory.retriever import (
    MemoryEmbedder,
    MemoryRetriever,
    MemoryRetrieverConfig,
)


class MemoryService:
    """Fachada única para memória pessoal e de longo prazo."""

    def __init__(
        self,
        repository: MemoryRepository,
        *,
        policy: MemoryPolicy | None = None,
        extractor: MemoryExtractor | None = None,
        retriever: MemoryRetriever | None = None,
    ) -> None:
        self.repository = repository
        self.policy = policy or MemoryPolicy()
        self.extractor = extractor or MemoryExtractor()
        self.retriever = retriever or MemoryRetriever(repository)

    def remember(
        self,
        *,
        key: str,
        value: str,
        kind: MemoryKind = MemoryKind.FACT,
        subject: str = "user",
        importance: float = 0.70,
        confidence: float = 1.0,
        sensitivity: MemorySensitivity = MemorySensitivity.NORMAL,
        source: str = "manual",
        explicit: bool = True,
        expires_at: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> MemoryWriteResult:
        from memory.models import MemoryCandidate

        candidate = MemoryCandidate(
            key=key,
            value=value,
            kind=kind,
            subject=subject,
            importance=importance,
            confidence=confidence,
            sensitivity=sensitivity,
            source=source,
            explicit=explicit,
            expires_at=expires_at,
            metadata=dict(metadata or {}),
        )
        return self.repository.upsert(
            candidate,
            policy=self.policy,
            automatic=not explicit,
        )

    def set_preference(
        self,
        key: str,
        value: str,
        *,
        subject: str = "user",
        importance: float = 0.85,
        source: str = "manual",
    ) -> MemoryWriteResult:
        return self.remember(
            key=key,
            value=value,
            kind=MemoryKind.PREFERENCE,
            subject=subject,
            importance=importance,
            source=source,
            explicit=True,
        )

    def get_preference(
        self,
        key: str,
        *,
        subject: str = "user",
    ) -> MemoryRecord | None:
        records = self.repository.find_by_key(
            key,
            subject=subject,
            kind=MemoryKind.PREFERENCE,
        )
        return records[0] if records else None

    def learn_from_message(
        self,
        text: str,
        *,
        source: str = "conversation",
        source_message_id: str | None = None,
    ) -> tuple[
        MemoryExtractionResult,
        tuple[MemoryWriteResult, ...],
    ]:
        extraction = self.extractor.extract(
            text,
            source=source,
            source_message_id=source_message_id,
        )
        results = tuple(
            self.repository.upsert(
                candidate,
                policy=self.policy,
                automatic=not candidate.explicit,
            )
            for candidate in extraction.candidates
        )
        return extraction, results

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        subject: str = "user",
        kinds: Iterable[MemoryKind] | None = None,
    ):
        return self.retriever.retrieve(
            query,
            limit=limit,
            subject=subject,
            kinds=kinds,
        )

    def build_context(
        self,
        query: str,
        *,
        limit: int = 8,
        maximum_characters: int = 2400,
        subject: str = "user",
        kinds: Iterable[MemoryKind] | None = None,
    ) -> MemoryContextResult:
        return self.retriever.build_context(
            query,
            limit=limit,
            maximum_characters=maximum_characters,
            subject=subject,
            kinds=kinds,
        )

    def list_memories(
        self,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        subject: str | None = "user",
        kinds: Iterable[MemoryKind] | None = None,
        limit: int = 200,
        offset: int = 0,
    ) -> tuple[MemoryRecord, ...]:
        return self.repository.list(
            status=status,
            subject=subject,
            kinds=kinds,
            limit=limit,
            offset=offset,
        )

    def archive(
        self,
        memory_id: str,
        *,
        reason: str = "",
    ) -> MemoryRecord | None:
        return self.repository.set_status(
            memory_id,
            MemoryStatus.ARCHIVED,
            reason=reason,
        )

    def restore(
        self,
        memory_id: str,
        *,
        reason: str = "",
    ) -> MemoryRecord | None:
        return self.repository.set_status(
            memory_id,
            MemoryStatus.ACTIVE,
            reason=reason,
        )

    def forget(
        self,
        query: str,
        *,
        subject: str = "user",
        hard_delete: bool = False,
        limit: int = 50,
    ) -> tuple[str, ...]:
        return self.repository.forget_matching(
            query,
            subject=subject,
            hard_delete=hard_delete,
            limit=limit,
        )

    def forget_by_id(
        self,
        memory_id: str,
        *,
        hard_delete: bool = False,
        reason: str = "",
    ) -> bool:
        memory = self.repository.get(memory_id)
        if memory is None:
            return False
        if hard_delete:
            return self.repository.delete(memory_id)
        updated = self.repository.set_status(
            memory_id,
            MemoryStatus.FORGOTTEN,
            reason=reason,
        )
        return updated is not None

    def clear(
        self,
        *,
        subject: str | None = "user",
        hard_delete: bool = False,
    ) -> int:
        return self.repository.clear(
            subject=subject,
            hard_delete=hard_delete,
        )

    def events(
        self,
        memory_id: str,
        *,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        return self.repository.events(memory_id, limit=limit)

    def stats(self) -> dict[str, Any]:
        return self.repository.stats()

    def close(self) -> None:
        """Mantido para compatibilidade com o ciclo de vida do Alfred."""


def create_default_memory_service(
    database_path: str | Path,
    *,
    chat_provider: ChatProvider | None = None,
    embedder: MemoryEmbedder | None = None,
    policy_config: MemoryPolicyConfig | None = None,
    extractor_config: MemoryExtractorConfig | None = None,
    retriever_config: MemoryRetrieverConfig | None = None,
) -> MemoryService:
    repository = MemoryRepository(database_path)
    policy = MemoryPolicy(policy_config)
    extractor = MemoryExtractor(
        chat_provider=chat_provider,
        config=extractor_config,
    )
    retriever = MemoryRetriever(
        repository,
        embedder=embedder,
        config=retriever_config,
    )
    return MemoryService(
        repository,
        policy=policy,
        extractor=extractor,
        retriever=retriever,
    )
