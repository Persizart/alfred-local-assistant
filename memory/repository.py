from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from memory.models import (
    MemoryCandidate,
    MemoryKind,
    MemoryRecord,
    MemorySensitivity,
    MemoryStatus,
    MemoryWriteResult,
    json_safe,
    normalize_text,
    utc_now,
)
from memory.policy import MemoryPolicy


class MemoryRepositoryError(RuntimeError):
    """Erro de persistência da memória de longo prazo."""


class MemoryRepository:
    SCHEMA_VERSION = 1

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(
            self.database_path,
            timeout=15.0,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")

        try:
            yield connection
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        try:
            with self._connect() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS memory_schema (
                        version INTEGER NOT NULL,
                        applied_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS long_term_memories (
                        memory_id TEXT PRIMARY KEY,
                        memory_key TEXT NOT NULL,
                        normalized_key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        subject TEXT NOT NULL,
                        fingerprint TEXT NOT NULL,
                        importance REAL NOT NULL,
                        confidence REAL NOT NULL,
                        sensitivity TEXT NOT NULL,
                        status TEXT NOT NULL,
                        source TEXT NOT NULL,
                        explicit INTEGER NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        last_accessed_at TEXT,
                        access_count INTEGER NOT NULL DEFAULT 0,
                        expires_at TEXT,
                        metadata_json TEXT NOT NULL DEFAULT '{}',
                        embedding_json TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_memories_lookup
                    ON long_term_memories(
                        status,
                        subject,
                        kind,
                        normalized_key
                    );

                    CREATE INDEX IF NOT EXISTS idx_memories_fingerprint
                    ON long_term_memories(fingerprint);

                    CREATE INDEX IF NOT EXISTS idx_memories_updated
                    ON long_term_memories(updated_at DESC);

                    CREATE TABLE IF NOT EXISTS memory_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        memory_id TEXT,
                        event_type TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        details_json TEXT NOT NULL DEFAULT '{}',
                        FOREIGN KEY(memory_id)
                            REFERENCES long_term_memories(memory_id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_memory_events_memory
                    ON memory_events(memory_id, event_id DESC);
                    """
                )
                current = connection.execute(
                    "SELECT MAX(version) AS version FROM memory_schema"
                ).fetchone()["version"]
                if current is None:
                    connection.execute(
                        """
                        INSERT INTO memory_schema(version, applied_at)
                        VALUES (?, ?)
                        """,
                        (self.SCHEMA_VERSION, utc_now()),
                    )
                connection.commit()
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível inicializar a memória: {error}"
            ) from error

    @staticmethod
    def _json_dump(value: object) -> str:
        return json.dumps(
            json_safe(value),
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _json_load(value: str | None, *, default: object) -> object:
        if not value:
            return default
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _expired(expires_at: str | None) -> bool:
        if not expires_at:
            return False
        try:
            parsed = datetime.fromisoformat(expires_at)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed <= datetime.now(timezone.utc)
        except ValueError:
            return False

    def _row_to_record(self, row: sqlite3.Row) -> MemoryRecord:
        raw_embedding = self._json_load(
            row["embedding_json"],
            default=None,
        )
        embedding = (
            tuple(float(item) for item in raw_embedding)
            if isinstance(raw_embedding, list)
            else None
        )
        metadata = self._json_load(row["metadata_json"], default={})
        if not isinstance(metadata, dict):
            metadata = {}

        return MemoryRecord(
            memory_id=str(row["memory_id"]),
            key=str(row["memory_key"]),
            value=str(row["value"]),
            kind=MemoryKind(str(row["kind"])),
            subject=str(row["subject"]),
            normalized_key=str(row["normalized_key"]),
            fingerprint=str(row["fingerprint"]),
            importance=float(row["importance"]),
            confidence=float(row["confidence"]),
            sensitivity=MemorySensitivity(str(row["sensitivity"])),
            status=MemoryStatus(str(row["status"])),
            source=str(row["source"]),
            explicit=bool(row["explicit"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            last_accessed_at=(
                str(row["last_accessed_at"])
                if row["last_accessed_at"] is not None
                else None
            ),
            access_count=int(row["access_count"]),
            expires_at=(
                str(row["expires_at"])
                if row["expires_at"] is not None
                else None
            ),
            metadata=metadata,
            embedding=embedding,
        )

    def _event(
        self,
        connection: sqlite3.Connection,
        memory_id: str | None,
        event_type: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        connection.execute(
            """
            INSERT INTO memory_events(
                memory_id,
                event_type,
                created_at,
                details_json
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                memory_id,
                event_type,
                utc_now(),
                self._json_dump(dict(details or {})),
            ),
        )

    def upsert(
        self,
        candidate: MemoryCandidate,
        *,
        policy: MemoryPolicy,
        automatic: bool,
        embedding: Sequence[float] | None = None,
    ) -> MemoryWriteResult:
        decision = policy.evaluate(candidate, automatic=automatic)
        if not decision.allowed or decision.candidate is None:
            return MemoryWriteResult(
                action="rejected",
                memory=None,
                reason=decision.reason,
            )

        candidate = decision.candidate
        fingerprint = policy.fingerprint(candidate)
        now = utc_now()

        try:
            with self._connect() as connection:
                existing_row = connection.execute(
                    """
                    SELECT *
                    FROM long_term_memories
                    WHERE status = ?
                      AND subject = ?
                      AND kind = ?
                      AND (
                            normalized_key = ?
                            OR fingerprint = ?
                      )
                    ORDER BY
                        CASE WHEN normalized_key = ? THEN 0 ELSE 1 END,
                        updated_at DESC
                    LIMIT 1
                    """,
                    (
                        MemoryStatus.ACTIVE.value,
                        candidate.subject,
                        candidate.kind.value,
                        candidate.normalized_key,
                        fingerprint,
                        candidate.normalized_key,
                    ),
                ).fetchone()

                if existing_row is None:
                    record = MemoryRecord.new(
                        candidate,
                        fingerprint=fingerprint,
                        embedding=embedding,
                    )
                    connection.execute(
                        """
                        INSERT INTO long_term_memories(
                            memory_id,
                            memory_key,
                            normalized_key,
                            value,
                            kind,
                            subject,
                            fingerprint,
                            importance,
                            confidence,
                            sensitivity,
                            status,
                            source,
                            explicit,
                            created_at,
                            updated_at,
                            expires_at,
                            metadata_json,
                            embedding_json
                        )
                        VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                            ?, ?, ?
                        )
                        """,
                        (
                            record.memory_id,
                            record.key,
                            record.normalized_key,
                            record.value,
                            record.kind.value,
                            record.subject,
                            record.fingerprint,
                            record.importance,
                            record.confidence,
                            record.sensitivity.value,
                            record.status.value,
                            record.source,
                            int(record.explicit),
                            record.created_at,
                            record.updated_at,
                            record.expires_at,
                            self._json_dump(record.metadata),
                            (
                                self._json_dump(list(record.embedding))
                                if record.embedding is not None
                                else None
                            ),
                        ),
                    )
                    self._event(
                        connection,
                        record.memory_id,
                        "created",
                        {"automatic": automatic},
                    )
                    connection.commit()
                    return MemoryWriteResult(
                        action="created",
                        memory=record,
                        reason="Nova memória criada.",
                    )

                existing = self._row_to_record(existing_row)
                same_value = (
                    normalize_text(existing.value)
                    == normalize_text(candidate.value)
                )
                merged_metadata = dict(existing.metadata)
                merged_metadata.update(dict(candidate.metadata))
                merged_importance = max(
                    existing.importance,
                    candidate.importance,
                )
                merged_confidence = min(
                    1.0,
                    max(existing.confidence, candidate.confidence)
                    + (0.03 if same_value else 0.0),
                )
                final_embedding = (
                    tuple(float(item) for item in embedding)
                    if embedding is not None
                    else existing.embedding
                )
                action = "reinforced" if same_value else "updated"

                connection.execute(
                    """
                    UPDATE long_term_memories
                    SET memory_key = ?,
                        normalized_key = ?,
                        value = ?,
                        fingerprint = ?,
                        importance = ?,
                        confidence = ?,
                        sensitivity = ?,
                        source = ?,
                        explicit = ?,
                        updated_at = ?,
                        expires_at = ?,
                        metadata_json = ?,
                        embedding_json = ?
                    WHERE memory_id = ?
                    """,
                    (
                        candidate.key,
                        candidate.normalized_key,
                        candidate.value,
                        fingerprint,
                        merged_importance,
                        merged_confidence,
                        candidate.sensitivity.value,
                        candidate.source,
                        int(existing.explicit or candidate.explicit),
                        now,
                        candidate.expires_at or existing.expires_at,
                        self._json_dump(merged_metadata),
                        (
                            self._json_dump(list(final_embedding))
                            if final_embedding is not None
                            else None
                        ),
                        existing.memory_id,
                    ),
                )
                self._event(
                    connection,
                    existing.memory_id,
                    action,
                    {
                        "automatic": automatic,
                        "previous_value": (
                            None if same_value else existing.value
                        ),
                    },
                )
                connection.commit()
                updated = self.get(existing.memory_id)
                return MemoryWriteResult(
                    action=action,
                    memory=updated,
                    reason=(
                        "Memória existente reforçada."
                        if same_value
                        else "Memória existente atualizada."
                    ),
                )
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível salvar a memória: {error}"
            ) from error

    def get(self, memory_id: str) -> MemoryRecord | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT *
                    FROM long_term_memories
                    WHERE memory_id = ?
                    """,
                    (memory_id,),
                ).fetchone()
            return self._row_to_record(row) if row is not None else None
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível consultar a memória: {error}"
            ) from error

    def list(
        self,
        *,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        subject: str | None = None,
        kinds: Iterable[MemoryKind] | None = None,
        limit: int = 200,
        offset: int = 0,
        include_expired: bool = False,
    ) -> tuple[MemoryRecord, ...]:
        if limit < 1 or limit > 5000:
            raise ValueError("limit deve estar entre 1 e 5000.")
        if offset < 0:
            raise ValueError("offset não pode ser negativo.")

        clauses = ["status = ?"]
        parameters: list[object] = [MemoryStatus(status).value]
        if subject is not None:
            clauses.append("subject = ?")
            parameters.append(subject)

        kind_values = tuple(MemoryKind(item).value for item in (kinds or ()))
        if kind_values:
            placeholders = ",".join("?" for _ in kind_values)
            clauses.append(f"kind IN ({placeholders})")
            parameters.extend(kind_values)

        parameters.extend((limit, offset))
        query = f"""
            SELECT *
            FROM long_term_memories
            WHERE {' AND '.join(clauses)}
            ORDER BY importance DESC, updated_at DESC
            LIMIT ? OFFSET ?
        """

        try:
            with self._connect() as connection:
                rows = connection.execute(
                    query,
                    tuple(parameters),
                ).fetchall()
            records = tuple(self._row_to_record(row) for row in rows)
            if include_expired:
                return records
            return tuple(
                record
                for record in records
                if not self._expired(record.expires_at)
            )
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível listar as memórias: {error}"
            ) from error

    def find_by_key(
        self,
        key: str,
        *,
        subject: str = "user",
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        normalized = normalize_text(key)
        clauses = [
            "status = ?",
            "subject = ?",
            "normalized_key = ?",
        ]
        parameters: list[object] = [
            MemoryStatus.ACTIVE.value,
            subject,
            normalized,
        ]
        if kind is not None:
            clauses.append("kind = ?")
            parameters.append(MemoryKind(kind).value)

        try:
            with self._connect() as connection:
                rows = connection.execute(
                    f"""
                    SELECT *
                    FROM long_term_memories
                    WHERE {' AND '.join(clauses)}
                    ORDER BY updated_at DESC
                    """,
                    tuple(parameters),
                ).fetchall()
            return tuple(
                record
                for record in (self._row_to_record(row) for row in rows)
                if not self._expired(record.expires_at)
            )
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível buscar a memória: {error}"
            ) from error

    def update_embedding(
        self,
        memory_id: str,
        embedding: Sequence[float],
    ) -> None:
        values = tuple(float(item) for item in embedding)
        try:
            with self._connect() as connection:
                connection.execute(
                    """
                    UPDATE long_term_memories
                    SET embedding_json = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (
                        self._json_dump(list(values)),
                        utc_now(),
                        memory_id,
                    ),
                )
                self._event(
                    connection,
                    memory_id,
                    "embedding_updated",
                    {"dimensions": len(values)},
                )
                connection.commit()
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível atualizar o embedding: {error}"
            ) from error

    def mark_accessed(self, memory_ids: Iterable[str]) -> None:
        identifiers = tuple(dict.fromkeys(str(item) for item in memory_ids))
        if not identifiers:
            return
        now = utc_now()
        try:
            with self._connect() as connection:
                connection.executemany(
                    """
                    UPDATE long_term_memories
                    SET last_accessed_at = ?,
                        access_count = access_count + 1
                    WHERE memory_id = ?
                    """,
                    ((now, item) for item in identifiers),
                )
                connection.commit()
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível registrar o acesso: {error}"
            ) from error

    def set_status(
        self,
        memory_id: str,
        status: MemoryStatus,
        *,
        reason: str = "",
    ) -> MemoryRecord | None:
        status = MemoryStatus(status)
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    UPDATE long_term_memories
                    SET status = ?, updated_at = ?
                    WHERE memory_id = ?
                    """,
                    (status.value, utc_now(), memory_id),
                )
                if cursor.rowcount:
                    self._event(
                        connection,
                        memory_id,
                        f"status_{status.value}",
                        {"reason": reason},
                    )
                connection.commit()
            return self.get(memory_id)
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível alterar a memória: {error}"
            ) from error

    def delete(self, memory_id: str) -> bool:
        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    "DELETE FROM long_term_memories WHERE memory_id = ?",
                    (memory_id,),
                )
                connection.commit()
            return bool(cursor.rowcount)
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível apagar a memória: {error}"
            ) from error

    def forget_matching(
        self,
        query: str,
        *,
        subject: str = "user",
        hard_delete: bool = False,
        limit: int = 50,
    ) -> tuple[str, ...]:
        normalized_query = normalize_text(query)
        if not normalized_query:
            return ()

        records = self.list(
            status=MemoryStatus.ACTIVE,
            subject=subject,
            limit=1000,
        )
        matched = tuple(
            record.memory_id
            for record in records
            if normalized_query
            in normalize_text(f"{record.key} {record.value}")
        )[:limit]
        if not matched:
            return ()

        for memory_id in matched:
            if hard_delete:
                self.delete(memory_id)
            else:
                self.set_status(
                    memory_id,
                    MemoryStatus.FORGOTTEN,
                    reason=f"Correspondência com: {query}",
                )
        return matched

    def clear(
        self,
        *,
        subject: str | None = None,
        hard_delete: bool = False,
    ) -> int:
        records = self.list(
            status=MemoryStatus.ACTIVE,
            subject=subject,
            limit=5000,
            include_expired=True,
        )
        for record in records:
            if hard_delete:
                self.delete(record.memory_id)
            else:
                self.set_status(
                    record.memory_id,
                    MemoryStatus.FORGOTTEN,
                    reason="Limpeza solicitada pelo usuário.",
                )
        return len(records)

    def events(
        self,
        memory_id: str,
        *,
        limit: int = 100,
    ) -> tuple[dict[str, Any], ...]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT event_id, memory_id, event_type,
                           created_at, details_json
                    FROM memory_events
                    WHERE memory_id = ?
                    ORDER BY event_id DESC
                    LIMIT ?
                    """,
                    (memory_id, limit),
                ).fetchall()
            return tuple(
                {
                    "event_id": int(row["event_id"]),
                    "memory_id": row["memory_id"],
                    "event_type": str(row["event_type"]),
                    "created_at": str(row["created_at"]),
                    "details": self._json_load(
                        row["details_json"],
                        default={},
                    ),
                }
                for row in rows
            )
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível consultar o histórico: {error}"
            ) from error

    def stats(self) -> dict[str, Any]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT status, kind, sensitivity, COUNT(*) AS total
                    FROM long_term_memories
                    GROUP BY status, kind, sensitivity
                    """
                ).fetchall()
        except sqlite3.Error as error:
            raise MemoryRepositoryError(
                f"Não foi possível consultar as estatísticas: {error}"
            ) from error

        by_status: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        by_sensitivity: dict[str, int] = {}
        total = 0
        for row in rows:
            count = int(row["total"])
            total += count
            status = str(row["status"])
            kind = str(row["kind"])
            sensitivity = str(row["sensitivity"])
            by_status[status] = by_status.get(status, 0) + count
            by_kind[kind] = by_kind.get(kind, 0) + count
            by_sensitivity[sensitivity] = (
                by_sensitivity.get(sensitivity, 0) + count
            )

        return {
            "total": total,
            "by_status": by_status,
            "by_kind": by_kind,
            "by_sensitivity": by_sensitivity,
            "database_path": str(self.database_path),
            "schema_version": self.SCHEMA_VERSION,
        }