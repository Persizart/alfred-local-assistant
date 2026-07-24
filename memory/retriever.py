from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Protocol, Sequence

from memory.models import (
    MemoryContextResult,
    MemoryKind,
    MemoryRecord,
    MemorySearchHit,
)
from memory.repository import MemoryRepository


class MemoryEmbedder(Protocol):
    def embed(self, text: str) -> Sequence[float]:
        ...


@dataclass(frozen=True, slots=True)
class MemoryRetrieverConfig:
    maximum_candidates: int = 1000
    default_limit: int = 8
    minimum_score: float = 0.16
    lexical_weight: float = 0.58
    semantic_weight: float = 0.30
    quality_weight: float = 0.12
    maximum_context_characters: int = 2400


class MemoryRetriever:
    def __init__(
        self,
        repository: MemoryRepository,
        *,
        embedder: MemoryEmbedder | None = None,
        config: MemoryRetrieverConfig | None = None,
    ) -> None:
        self.repository = repository
        self.embedder = embedder
        self.config = config or MemoryRetrieverConfig()

    @staticmethod
    def _normalize(text: str) -> str:
        normalized = unicodedata.normalize("NFKD", text)
        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )
        normalized = normalized.casefold()
        return re.sub(r"[^a-z0-9]+", " ", normalized).strip()

    @classmethod
    def _tokens(cls, text: str) -> set[str]:
        return {
            token
            for token in cls._normalize(text).split()
            if len(token) > 1
        }

    @staticmethod
    def _cosine(
        left: Sequence[float],
        right: Sequence[float],
    ) -> float:
        if len(left) != len(right) or not left:
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return max(0.0, min(1.0, dot / (left_norm * right_norm)))

    @staticmethod
    def _recency_score(updated_at: str) -> float:
        try:
            updated = datetime.fromisoformat(updated_at)
            if updated.tzinfo is None:
                updated = updated.replace(tzinfo=timezone.utc)
            age_days = max(
                0.0,
                (datetime.now(timezone.utc) - updated).total_seconds()
                / 86400.0,
            )
        except (TypeError, ValueError):
            return 0.4
        return math.exp(-age_days / 365.0)

    def _lexical_score(
        self,
        query: str,
        query_tokens: set[str],
        memory: MemoryRecord,
    ) -> float:
        searchable = f"{memory.key} {memory.subject} {memory.value}"
        normalized_query = self._normalize(query)
        normalized_memory = self._normalize(searchable)
        memory_tokens = self._tokens(searchable)

        if not query_tokens:
            return 0.0
        overlap = len(query_tokens & memory_tokens) / len(query_tokens)
        exact_bonus = (
            0.35
            if normalized_query and normalized_query in normalized_memory
            else 0.0
        )
        key_bonus = (
            0.20
            if query_tokens & self._tokens(memory.key)
            else 0.0
        )
        return min(1.0, overlap * 0.65 + exact_bonus + key_bonus)

    def _quality_score(self, memory: MemoryRecord) -> float:
        recency = self._recency_score(memory.updated_at)
        access = min(1.0, math.log1p(memory.access_count) / 5.0)
        return min(
            1.0,
            memory.importance * 0.45
            + memory.confidence * 0.35
            + recency * 0.15
            + access * 0.05,
        )

    def _ensure_embedding(
        self,
        memory: MemoryRecord,
    ) -> tuple[float, ...] | None:
        if memory.embedding is not None:
            return memory.embedding
        if self.embedder is None:
            return None
        embedding = tuple(
            float(item)
            for item in self.embedder.embed(
                f"{memory.key}: {memory.value}"
            )
        )
        self.repository.update_embedding(memory.memory_id, embedding)
        return embedding

    def retrieve(
        self,
        query: str,
        *,
        limit: int | None = None,
        subject: str = "user",
        kinds: Iterable[MemoryKind] | None = None,
        minimum_score: float | None = None,
    ) -> tuple[MemorySearchHit, ...]:
        query = str(query or "").strip()
        if not query:
            return ()

        limit = limit or self.config.default_limit
        threshold = (
            self.config.minimum_score
            if minimum_score is None
            else float(minimum_score)
        )
        records = self.repository.list(
            subject=subject,
            kinds=kinds,
            limit=self.config.maximum_candidates,
        )
        query_tokens = self._tokens(query)
        query_embedding: tuple[float, ...] | None = None
        if self.embedder is not None:
            query_embedding = tuple(
                float(item) for item in self.embedder.embed(query)
            )

        hits: list[MemorySearchHit] = []
        for memory in records:
            lexical = self._lexical_score(query, query_tokens, memory)
            semantic = 0.0
            if query_embedding is not None:
                memory_embedding = self._ensure_embedding(memory)
                if memory_embedding is not None:
                    semantic = self._cosine(
                        query_embedding,
                        memory_embedding,
                    )
            quality = self._quality_score(memory)

            if query_embedding is None:
                score = lexical * 0.82 + quality * 0.18
            else:
                score = (
                    lexical * self.config.lexical_weight
                    + semantic * self.config.semantic_weight
                    + quality * self.config.quality_weight
                )
            score = max(0.0, min(1.0, score))
            if score < threshold:
                continue

            reasons: list[str] = []
            if lexical >= 0.5:
                reasons.append("correspondência textual")
            if semantic >= 0.6:
                reasons.append("similaridade semântica")
            if memory.importance >= 0.8:
                reasons.append("alta importância")
            hits.append(
                MemorySearchHit(
                    memory=memory,
                    score=score,
                    lexical_score=lexical,
                    semantic_score=semantic,
                    reason=", ".join(reasons) or "relevância geral",
                )
            )

        hits.sort(
            key=lambda item: (
                item.score,
                item.memory.importance,
                item.memory.updated_at,
            ),
            reverse=True,
        )
        selected = tuple(hits[:limit])
        self.repository.mark_accessed(
            item.memory.memory_id for item in selected
        )
        return selected

    def build_context(
        self,
        query: str,
        *,
        limit: int | None = None,
        maximum_characters: int | None = None,
        subject: str = "user",
        kinds: Iterable[MemoryKind] | None = None,
    ) -> MemoryContextResult:
        hits = self.retrieve(
            query,
            limit=limit,
            subject=subject,
            kinds=kinds,
        )
        maximum = (
            maximum_characters
            or self.config.maximum_context_characters
        )
        lines: list[str] = []
        truncated = False
        for hit in hits:
            line = (
                f"- [{hit.memory.kind.value}] "
                f"{hit.memory.key}: {hit.memory.value}"
            )
            tentative = "\n".join(lines + [line])
            if len(tentative) > maximum:
                truncated = True
                break
            lines.append(line)

        text = "\n".join(lines)
        return MemoryContextResult(
            query=query,
            hits=hits,
            text=text,
            estimated_characters=len(text),
            truncated=truncated,
        )
