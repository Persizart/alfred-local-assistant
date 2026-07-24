from __future__ import annotations

import json
import math
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Mapping, Sequence


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clean_text(
    value: object,
    *,
    field_name: str,
    maximum: int = 4000,
) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        raise ValueError(f"{field_name} não pode estar vazio.")
    if len(text) > maximum:
        raise ValueError(
            f"{field_name} ultrapassa o limite de {maximum} caracteres."
        )
    return text


def normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.combining(character)
    )
    normalized = normalized.casefold()
    normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def clamp_score(value: float, *, field_name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{field_name} deve estar entre 0 e 1.")
    return number


def json_safe(value: object) -> Any:
    try:
        return json.loads(
            json.dumps(value, ensure_ascii=False, default=str)
        )
    except (TypeError, ValueError):
        return str(value)


class MemoryKind(StrEnum):
    IDENTITY = "identity"
    PREFERENCE = "preference"
    FACT = "fact"
    GOAL = "goal"
    PROJECT = "project"
    ROUTINE = "routine"
    CONSTRAINT = "constraint"
    RELATIONSHIP = "relationship"
    OTHER = "other"


class MemorySensitivity(StrEnum):
    NORMAL = "normal"
    PERSONAL = "personal"
    SENSITIVE = "sensitive"
    SECRET = "secret"


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"
    FORGOTTEN = "forgotten"


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    key: str
    value: str
    kind: MemoryKind = MemoryKind.FACT
    subject: str = "user"
    importance: float = 0.60
    confidence: float = 0.80
    sensitivity: MemorySensitivity = MemorySensitivity.NORMAL
    source: str = "conversation"
    explicit: bool = False
    expires_at: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "key",
            clean_text(self.key, field_name="key", maximum=160),
        )
        object.__setattr__(
            self,
            "value",
            clean_text(self.value, field_name="value", maximum=4000),
        )
        object.__setattr__(
            self,
            "subject",
            clean_text(self.subject, field_name="subject", maximum=120),
        )
        object.__setattr__(
            self,
            "source",
            clean_text(self.source, field_name="source", maximum=240),
        )
        object.__setattr__(self, "kind", MemoryKind(self.kind))
        object.__setattr__(
            self,
            "sensitivity",
            MemorySensitivity(self.sensitivity),
        )
        object.__setattr__(
            self,
            "importance",
            clamp_score(self.importance, field_name="importance"),
        )
        object.__setattr__(
            self,
            "confidence",
            clamp_score(self.confidence, field_name="confidence"),
        )
        object.__setattr__(
            self,
            "metadata",
            json_safe(dict(self.metadata)),
        )

    @property
    def normalized_key(self) -> str:
        return normalize_text(self.key)


@dataclass(frozen=True, slots=True)
class MemoryRecord:
    memory_id: str
    key: str
    value: str
    kind: MemoryKind
    subject: str
    normalized_key: str
    fingerprint: str
    importance: float
    confidence: float
    sensitivity: MemorySensitivity
    status: MemoryStatus
    source: str
    explicit: bool
    created_at: str
    updated_at: str
    last_accessed_at: str | None = None
    access_count: int = 0
    expires_at: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    embedding: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "memory_id",
            clean_text(
                self.memory_id,
                field_name="memory_id",
                maximum=80,
            ),
        )
        object.__setattr__(self, "kind", MemoryKind(self.kind))
        object.__setattr__(
            self,
            "sensitivity",
            MemorySensitivity(self.sensitivity),
        )
        object.__setattr__(self, "status", MemoryStatus(self.status))
        object.__setattr__(
            self,
            "importance",
            clamp_score(self.importance, field_name="importance"),
        )
        object.__setattr__(
            self,
            "confidence",
            clamp_score(self.confidence, field_name="confidence"),
        )
        object.__setattr__(
            self,
            "metadata",
            json_safe(dict(self.metadata)),
        )
        if self.access_count < 0:
            raise ValueError("access_count não pode ser negativo.")
        if self.embedding is not None:
            object.__setattr__(
                self,
                "embedding",
                tuple(float(item) for item in self.embedding),
            )

    @classmethod
    def new(
        cls,
        candidate: MemoryCandidate,
        *,
        fingerprint: str,
        embedding: Sequence[float] | None = None,
    ) -> "MemoryRecord":
        now = utc_now()
        return cls(
            memory_id=uuid.uuid4().hex,
            key=candidate.key,
            value=candidate.value,
            kind=candidate.kind,
            subject=candidate.subject,
            normalized_key=candidate.normalized_key,
            fingerprint=fingerprint,
            importance=candidate.importance,
            confidence=candidate.confidence,
            sensitivity=candidate.sensitivity,
            status=MemoryStatus.ACTIVE,
            source=candidate.source,
            explicit=candidate.explicit,
            created_at=now,
            updated_at=now,
            expires_at=candidate.expires_at,
            metadata=candidate.metadata,
            embedding=(
                tuple(float(item) for item in embedding)
                if embedding is not None
                else None
            ),
        )

    def to_dict(
        self,
        *,
        include_embedding: bool = False,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {
            "memory_id": self.memory_id,
            "key": self.key,
            "value": self.value,
            "kind": self.kind.value,
            "subject": self.subject,
            "normalized_key": self.normalized_key,
            "fingerprint": self.fingerprint,
            "importance": self.importance,
            "confidence": self.confidence,
            "sensitivity": self.sensitivity.value,
            "status": self.status.value,
            "source": self.source,
            "explicit": self.explicit,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "expires_at": self.expires_at,
            "metadata": json_safe(dict(self.metadata)),
        }
        if include_embedding:
            data["embedding"] = (
                list(self.embedding)
                if self.embedding is not None
                else None
            )
        return data


@dataclass(frozen=True, slots=True)
class MemorySearchHit:
    memory: MemoryRecord
    score: float
    lexical_score: float = 0.0
    semantic_score: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "score",
            clamp_score(self.score, field_name="score"),
        )
        object.__setattr__(
            self,
            "lexical_score",
            clamp_score(
                self.lexical_score,
                field_name="lexical_score",
            ),
        )
        object.__setattr__(
            self,
            "semantic_score",
            clamp_score(
                self.semantic_score,
                field_name="semantic_score",
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory": self.memory.to_dict(),
            "score": self.score,
            "lexical_score": self.lexical_score,
            "semantic_score": self.semantic_score,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class MemoryExtractionResult:
    candidates: tuple[MemoryCandidate, ...]
    rejected: tuple[str, ...] = ()
    source_text: str = ""

    @property
    def count(self) -> int:
        return len(self.candidates)


@dataclass(frozen=True, slots=True)
class MemoryWriteResult:
    action: str
    memory: MemoryRecord | None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "memory": (
                self.memory.to_dict()
                if self.memory is not None
                else None
            ),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class MemoryContextResult:
    query: str
    hits: tuple[MemorySearchHit, ...]
    text: str
    estimated_characters: int
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "hits": [item.to_dict() for item in self.hits],
            "text": self.text,
            "estimated_characters": self.estimated_characters,
            "truncated": self.truncated,
        }
