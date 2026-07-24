from __future__ import annotations

import heapq
import json
import math
import sqlite3
import struct
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Sequence

from rag.chunker import DocumentChunk


class VectorStoreError(RuntimeError):
    """Erro ocorrido durante uma operação no banco vetorial."""


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """
    Representa um trecho encontrado por similaridade vetorial.
    """

    chunk_id: str
    source_id: str
    index: int
    text: str
    score: float
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "index": self.index,
            "text": self.text,
            "score": self.score,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class IndexedSource:
    """
    Informações resumidas sobre um documento indexado.
    """

    source_id: str
    chunk_count: int
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "chunk_count": self.chunk_count,
            "updated_at": self.updated_at,
        }


class SQLiteVectorStore:
    """
    Banco vetorial local baseado em SQLite.

    Os vetores são armazenados como números float32 em formato binário.
    A busca usa similaridade de cosseno calculada localmente.

    Essa implementação é adequada para uma base pessoal pequena ou média.
    Futuramente, o armazenamento pode ser trocado por FAISS, Qdrant,
    Chroma ou outro mecanismo sem alterar o restante do RAG.
    """

    def __init__(
        self,
        database_path: str | Path,
        *,
        collection: str = "alfred_documents",
    ) -> None:
        self.database_path = Path(
            database_path
        ).expanduser().resolve()

        self.collection = collection.strip()

        if not self.collection:
            raise VectorStoreError(
                "O nome da coleção não pode estar vazio."
            )

        if len(self.collection) > 100:
            raise VectorStoreError(
                "O nome da coleção é muito longo."
            )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize_database()

    @staticmethod
    def _utc_now() -> str:
        return datetime.now(
            UTC
        ).isoformat(
            timespec="seconds"
        )

    def _connect(self) -> sqlite3.Connection:
        try:
            connection = sqlite3.connect(
                self.database_path,
                timeout=30.0,
            )

        except sqlite3.Error as error:
            raise VectorStoreError(
                f"Não foi possível abrir o banco vetorial: {error}"
            ) from error

        connection.row_factory = sqlite3.Row

        connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        connection.execute(
            "PRAGMA journal_mode = WAL"
        )

        connection.execute(
            "PRAGMA synchronous = NORMAL"
        )

        connection.execute(
            "PRAGMA busy_timeout = 30000"
        )

        return connection

    def _initialize_database(self) -> None:
        schema = """
        CREATE TABLE IF NOT EXISTS vector_collections (
            name TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            dimensions INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS vector_chunks (
            collection TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            source_id TEXT NOT NULL,
            chunk_index INTEGER NOT NULL,
            text_content TEXT NOT NULL,
            start_char INTEGER NOT NULL,
            end_char INTEGER NOT NULL,
            metadata_json TEXT NOT NULL,
            vector_blob BLOB NOT NULL,
            dimensions INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,

            PRIMARY KEY (
                collection,
                chunk_id
            ),

            FOREIGN KEY (
                collection
            )
            REFERENCES vector_collections (
                name
            )
            ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_vector_chunks_source
        ON vector_chunks (
            collection,
            source_id
        );

        CREATE INDEX IF NOT EXISTS idx_vector_chunks_position
        ON vector_chunks (
            collection,
            source_id,
            chunk_index
        );
        """

        try:
            with self._connect() as connection:
                connection.executescript(
                    schema
                )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível inicializar o banco vetorial. "
                f"Motivo: {error}"
            ) from error

    @staticmethod
    def _validate_vector(
        vector: Sequence[float],
    ) -> list[float]:
        if isinstance(
            vector,
            (
                str,
                bytes,
                bytearray,
            ),
        ):
            raise VectorStoreError(
                "O vetor deve ser uma sequência de números."
            )

        if not vector:
            raise VectorStoreError(
                "O vetor não pode estar vazio."
            )

        validated: list[float] = []

        for value in vector:
            if isinstance(
                value,
                bool,
            ):
                raise VectorStoreError(
                    "O vetor contém um valor booleano inválido."
                )

            try:
                numeric_value = float(
                    value
                )

            except (
                TypeError,
                ValueError,
            ) as error:
                raise VectorStoreError(
                    "O vetor contém um valor que não é numérico."
                ) from error

            if not math.isfinite(
                numeric_value
            ):
                raise VectorStoreError(
                    "O vetor contém NaN ou infinito."
                )

            validated.append(
                numeric_value
            )

        return validated

    @classmethod
    def _normalize_vector(
        cls,
        vector: Sequence[float],
    ) -> list[float]:
        validated = cls._validate_vector(
            vector
        )

        squared_sum = math.fsum(
            value * value
            for value in validated
        )

        magnitude = math.sqrt(
            squared_sum
        )

        if magnitude == 0.0:
            raise VectorStoreError(
                "Não é possível armazenar um vetor de magnitude zero."
            )

        return [
            value / magnitude
            for value in validated
        ]

    @staticmethod
    def _encode_vector(
        vector: Sequence[float],
    ) -> bytes:
        try:
            return struct.pack(
                f"<{len(vector)}f",
                *vector,
            )

        except (
            struct.error,
            OverflowError,
        ) as error:
            raise VectorStoreError(
                "Não foi possível converter o vetor para formato binário."
            ) from error

    @staticmethod
    def _decode_vector(
        data: bytes,
        dimensions: int,
    ) -> tuple[float, ...]:
        expected_size = (
            dimensions
            * struct.calcsize("<f")
        )

        if len(data) != expected_size:
            raise VectorStoreError(
                "O vetor armazenado está corrompido ou possui "
                "dimensão incompatível."
            )

        try:
            return struct.unpack(
                f"<{dimensions}f",
                data,
            )

        except struct.error as error:
            raise VectorStoreError(
                "Não foi possível decodificar o vetor armazenado."
            ) from error

    @staticmethod
    def _serialize_metadata(
        metadata: dict[str, Any],
    ) -> str:
        try:
            return json.dumps(
                metadata,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )

        except (
            TypeError,
            ValueError,
        ) as error:
            raise VectorStoreError(
                "Os metadados do trecho não puderam ser convertidos "
                "para JSON."
            ) from error

    @staticmethod
    def _deserialize_metadata(
        metadata_json: str,
    ) -> dict[str, Any]:
        try:
            value = json.loads(
                metadata_json
            )

        except json.JSONDecodeError:
            return {
                "metadata_error": (
                    "Metadados armazenados em formato inválido."
                )
            }

        if not isinstance(
            value,
            dict,
        ):
            return {
                "metadata_value": value,
            }

        return value

    @staticmethod
    def _cosine_similarity(
        first: Sequence[float],
        second: Sequence[float],
    ) -> float:
        if len(first) != len(second):
            raise VectorStoreError(
                "Os vetores possuem dimensões diferentes."
            )

        score = math.fsum(
            first_value * second_value
            for first_value, second_value
            in zip(
                first,
                second,
                strict=True,
            )
        )

        return max(
            -1.0,
            min(
                1.0,
                score,
            ),
        )

    def register_collection(
        self,
        *,
        model: str,
        dimensions: int,
    ) -> None:
        model = model.strip()

        if not model:
            raise VectorStoreError(
                "O nome do modelo não pode estar vazio."
            )

        if dimensions < 1:
            raise VectorStoreError(
                "A dimensão dos vetores deve ser maior que zero."
            )

        now = self._utc_now()

        try:
            with self._connect() as connection:
                existing = connection.execute(
                    """
                    SELECT
                        model,
                        dimensions
                    FROM vector_collections
                    WHERE name = ?
                    """,
                    (
                        self.collection,
                    ),
                ).fetchone()

                if existing is None:
                    connection.execute(
                        """
                        INSERT INTO vector_collections (
                            name,
                            model,
                            dimensions,
                            created_at,
                            updated_at
                        )
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            self.collection,
                            model,
                            dimensions,
                            now,
                            now,
                        ),
                    )

                    return

                stored_model = str(
                    existing["model"]
                )

                stored_dimensions = int(
                    existing["dimensions"]
                )

                if stored_model != model:
                    raise VectorStoreError(
                        "A coleção já usa outro modelo de embeddings. "
                        f"Armazenado: {stored_model}. "
                        f"Recebido: {model}."
                    )

                if stored_dimensions != dimensions:
                    raise VectorStoreError(
                        "A dimensão recebida é diferente da dimensão "
                        "registrada na coleção. "
                        f"Armazenada: {stored_dimensions}. "
                        f"Recebida: {dimensions}."
                    )

                connection.execute(
                    """
                    UPDATE vector_collections
                    SET updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        now,
                        self.collection,
                    ),
                )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível registrar a coleção vetorial. "
                f"Motivo: {error}"
            ) from error

    def get_collection_info(
        self,
    ) -> dict[str, Any] | None:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT
                        name,
                        model,
                        dimensions,
                        created_at,
                        updated_at
                    FROM vector_collections
                    WHERE name = ?
                    """,
                    (
                        self.collection,
                    ),
                ).fetchone()

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível consultar a coleção vetorial. "
                f"Motivo: {error}"
            ) from error

        if row is None:
            return None

        return {
            "name": str(
                row["name"]
            ),
            "model": str(
                row["model"]
            ),
            "dimensions": int(
                row["dimensions"]
            ),
            "created_at": str(
                row["created_at"]
            ),
            "updated_at": str(
                row["updated_at"]
            ),
        }

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        vectors: Sequence[Sequence[float]],
        *,
        model: str,
        replace_sources: bool = False,
    ) -> int:
        """
        Insere ou atualiza trechos e seus vetores.

        Quando replace_sources for verdadeiro, todos os trechos antigos
        dos documentos recebidos são removidos antes da nova indexação.
        """

        if len(chunks) != len(vectors):
            raise VectorStoreError(
                "A quantidade de trechos é diferente da quantidade "
                "de vetores."
            )

        if not chunks:
            return 0

        prepared_records: list[
            tuple[
                DocumentChunk,
                list[float],
                bytes,
                str,
            ]
        ] = []

        expected_dimensions: int | None = None

        for chunk, vector in zip(
            chunks,
            vectors,
            strict=True,
        ):
            if not isinstance(
                chunk,
                DocumentChunk,
            ):
                raise VectorStoreError(
                    "Todos os itens devem ser instâncias de DocumentChunk."
                )

            normalized_vector = self._normalize_vector(
                vector
            )

            dimensions = len(
                normalized_vector
            )

            if expected_dimensions is None:
                expected_dimensions = dimensions

            elif dimensions != expected_dimensions:
                raise VectorStoreError(
                    "Os vetores recebidos possuem dimensões diferentes."
                )

            vector_blob = self._encode_vector(
                normalized_vector
            )

            metadata_json = self._serialize_metadata(
                chunk.metadata
            )

            prepared_records.append(
                (
                    chunk,
                    normalized_vector,
                    vector_blob,
                    metadata_json,
                )
            )

        if expected_dimensions is None:
            return 0

        self.register_collection(
            model=model,
            dimensions=expected_dimensions,
        )

        source_ids = sorted(
            {
                chunk.source_id
                for chunk in chunks
            }
        )

        now = self._utc_now()

        try:
            with self._connect() as connection:
                if replace_sources:
                    connection.executemany(
                        """
                        DELETE FROM vector_chunks
                        WHERE
                            collection = ?
                            AND source_id = ?
                        """,
                        [
                            (
                                self.collection,
                                source_id,
                            )
                            for source_id in source_ids
                        ],
                    )

                connection.executemany(
                    """
                    INSERT INTO vector_chunks (
                        collection,
                        chunk_id,
                        source_id,
                        chunk_index,
                        text_content,
                        start_char,
                        end_char,
                        metadata_json,
                        vector_blob,
                        dimensions,
                        created_at,
                        updated_at
                    )
                    VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    ON CONFLICT (
                        collection,
                        chunk_id
                    )
                    DO UPDATE SET
                        source_id = excluded.source_id,
                        chunk_index = excluded.chunk_index,
                        text_content = excluded.text_content,
                        start_char = excluded.start_char,
                        end_char = excluded.end_char,
                        metadata_json = excluded.metadata_json,
                        vector_blob = excluded.vector_blob,
                        dimensions = excluded.dimensions,
                        updated_at = excluded.updated_at
                    """,
                    [
                        (
                            self.collection,
                            chunk.chunk_id,
                            chunk.source_id,
                            chunk.index,
                            chunk.text,
                            chunk.start_char,
                            chunk.end_char,
                            metadata_json,
                            vector_blob,
                            len(normalized_vector),
                            now,
                            now,
                        )
                        for (
                            chunk,
                            normalized_vector,
                            vector_blob,
                            metadata_json,
                        )
                        in prepared_records
                    ],
                )

                connection.execute(
                    """
                    UPDATE vector_collections
                    SET updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        now,
                        self.collection,
                    ),
                )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível salvar os vetores no banco. "
                f"Motivo: {error}"
            ) from error

        return len(
            prepared_records
        )

    def search(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int = 5,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[VectorSearchResult]:
        """
        Busca os trechos mais semelhantes ao vetor da consulta.
        """

        if top_k < 1:
            raise VectorStoreError(
                "top_k deve ser maior que zero."
            )

        if top_k > 100:
            raise VectorStoreError(
                "top_k não pode ser maior que 100."
            )

        if (
            minimum_score is not None
            and not -1.0 <= minimum_score <= 1.0
        ):
            raise VectorStoreError(
                "minimum_score deve estar entre -1 e 1."
            )

        normalized_query = self._normalize_vector(
            query_vector
        )

        collection_info = self.get_collection_info()

        if collection_info is None:
            return []

        stored_dimensions = int(
            collection_info["dimensions"]
        )

        if len(normalized_query) != stored_dimensions:
            raise VectorStoreError(
                "A consulta possui dimensão incompatível com a coleção. "
                f"Esperada: {stored_dimensions}. "
                f"Recebida: {len(normalized_query)}."
            )

        parameters: list[Any] = [
            self.collection,
        ]

        query = """
        SELECT
            chunk_id,
            source_id,
            chunk_index,
            text_content,
            start_char,
            end_char,
            metadata_json,
            vector_blob,
            dimensions
        FROM vector_chunks
        WHERE collection = ?
        """

        clean_source_ids: list[str] = []

        if source_ids is not None:
            clean_source_ids = [
                str(source_id).strip()
                for source_id in source_ids
                if str(source_id).strip()
            ]

            if not clean_source_ids:
                return []

            placeholders = ", ".join(
                "?"
                for _ in clean_source_ids
            )

            query += (
                "\nAND source_id IN ("
                + placeholders
                + ")"
            )

            parameters.extend(
                clean_source_ids
            )

        scored_results: list[
            tuple[
                float,
                int,
                VectorSearchResult,
            ]
        ] = []

        sequence_number = 0

        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    query,
                    parameters,
                )

                for row in cursor:
                    dimensions = int(
                        row["dimensions"]
                    )

                    stored_vector = self._decode_vector(
                        row["vector_blob"],
                        dimensions,
                    )

                    score = self._cosine_similarity(
                        normalized_query,
                        stored_vector,
                    )

                    if (
                        minimum_score is not None
                        and score < minimum_score
                    ):
                        continue

                    result = VectorSearchResult(
                        chunk_id=str(
                            row["chunk_id"]
                        ),
                        source_id=str(
                            row["source_id"]
                        ),
                        index=int(
                            row["chunk_index"]
                        ),
                        text=str(
                            row["text_content"]
                        ),
                        score=score,
                        start_char=int(
                            row["start_char"]
                        ),
                        end_char=int(
                            row["end_char"]
                        ),
                        metadata=self._deserialize_metadata(
                            str(
                                row["metadata_json"]
                            )
                        ),
                    )

                    heapq.heappush(
                        scored_results,
                        (
                            score,
                            sequence_number,
                            result,
                        ),
                    )

                    sequence_number += 1

                    if len(
                        scored_results
                    ) > top_k:
                        heapq.heappop(
                            scored_results
                        )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível pesquisar no banco vetorial. "
                f"Motivo: {error}"
            ) from error

        ordered = sorted(
            scored_results,
            key=lambda item: item[0],
            reverse=True,
        )

        return [
            result
            for _, _, result in ordered
        ]

    def get_chunk(
        self,
        chunk_id: str,
    ) -> VectorSearchResult | None:
        chunk_id = chunk_id.strip()

        if not chunk_id:
            raise VectorStoreError(
                "chunk_id não pode estar vazio."
            )

        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT
                        chunk_id,
                        source_id,
                        chunk_index,
                        text_content,
                        start_char,
                        end_char,
                        metadata_json
                    FROM vector_chunks
                    WHERE
                        collection = ?
                        AND chunk_id = ?
                    """,
                    (
                        self.collection,
                        chunk_id,
                    ),
                ).fetchone()

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível recuperar o trecho. "
                f"Motivo: {error}"
            ) from error

        if row is None:
            return None

        return VectorSearchResult(
            chunk_id=str(
                row["chunk_id"]
            ),
            source_id=str(
                row["source_id"]
            ),
            index=int(
                row["chunk_index"]
            ),
            text=str(
                row["text_content"]
            ),
            score=1.0,
            start_char=int(
                row["start_char"]
            ),
            end_char=int(
                row["end_char"]
            ),
            metadata=self._deserialize_metadata(
                str(
                    row["metadata_json"]
                )
            ),
        )

    def delete_source(
        self,
        source_id: str,
    ) -> int:
        source_id = source_id.strip()

        if not source_id:
            raise VectorStoreError(
                "source_id não pode estar vazio."
            )

        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    DELETE FROM vector_chunks
                    WHERE
                        collection = ?
                        AND source_id = ?
                    """,
                    (
                        self.collection,
                        source_id,
                    ),
                )

                deleted_count = cursor.rowcount

                connection.execute(
                    """
                    UPDATE vector_collections
                    SET updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        self._utc_now(),
                        self.collection,
                    ),
                )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível remover o documento indexado. "
                f"Motivo: {error}"
            ) from error

        return max(
            deleted_count,
            0,
        )

    def list_sources(
        self,
    ) -> list[IndexedSource]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT
                        source_id,
                        COUNT(*) AS chunk_count,
                        MAX(updated_at) AS updated_at
                    FROM vector_chunks
                    WHERE collection = ?
                    GROUP BY source_id
                    ORDER BY source_id COLLATE NOCASE
                    """,
                    (
                        self.collection,
                    ),
                ).fetchall()

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível listar os documentos indexados. "
                f"Motivo: {error}"
            ) from error

        return [
            IndexedSource(
                source_id=str(
                    row["source_id"]
                ),
                chunk_count=int(
                    row["chunk_count"]
                ),
                updated_at=str(
                    row["updated_at"]
                ),
            )
            for row in rows
        ]

    def count_chunks(
        self,
    ) -> int:
        try:
            with self._connect() as connection:
                row = connection.execute(
                    """
                    SELECT COUNT(*) AS total
                    FROM vector_chunks
                    WHERE collection = ?
                    """,
                    (
                        self.collection,
                    ),
                ).fetchone()

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível contar os trechos indexados. "
                f"Motivo: {error}"
            ) from error

        if row is None:
            return 0

        return int(
            row["total"]
        )

    def clear_collection(
        self,
    ) -> int:
        """
        Remove todos os trechos da coleção, mantendo sua configuração.
        """

        try:
            with self._connect() as connection:
                cursor = connection.execute(
                    """
                    DELETE FROM vector_chunks
                    WHERE collection = ?
                    """,
                    (
                        self.collection,
                    ),
                )

                deleted_count = cursor.rowcount

                connection.execute(
                    """
                    UPDATE vector_collections
                    SET updated_at = ?
                    WHERE name = ?
                    """,
                    (
                        self._utc_now(),
                        self.collection,
                    ),
                )

        except sqlite3.Error as error:
            raise VectorStoreError(
                "Não foi possível limpar a coleção vetorial. "
                f"Motivo: {error}"
            ) from error

        return max(
            deleted_count,
            0,
        )