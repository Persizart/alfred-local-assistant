from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from rag.embeddings import EmbeddingProvider
from rag.vector_store import (
    SQLiteVectorStore,
    VectorSearchResult,
)


class RetrievalError(RuntimeError):
    """Erro ocorrido durante a recuperação de informações."""


@dataclass(frozen=True, slots=True)
class RetrieverConfig:
    """
    Configurações da pesquisa semântica.

    top_k:
        Quantidade máxima de trechos retornados.

    minimum_score:
        Similaridade mínima aceita, entre -1 e 1.

    max_context_chars:
        Limite total de caracteres usados no contexto enviado ao modelo.

    include_metadata:
        Inclui informações dos arquivos no contexto formatado.
    """

    top_k: int = 5
    minimum_score: float | None = 0.20
    max_context_chars: int = 8_000
    include_metadata: bool = True

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise RetrievalError(
                "top_k deve ser maior que zero."
            )

        if self.top_k > 100:
            raise RetrievalError(
                "top_k não pode ser maior que 100."
            )

        if (
            self.minimum_score is not None
            and not -1.0 <= self.minimum_score <= 1.0
        ):
            raise RetrievalError(
                "minimum_score deve estar entre -1 e 1."
            )

        if self.max_context_chars < 500:
            raise RetrievalError(
                "max_context_chars deve ser igual ou maior que 500."
            )


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """
    Trecho recuperado e preparado para uso pelo Alfred.
    """

    chunk_id: str
    source_id: str
    index: int
    text: str
    score: float
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_search_result(
        cls,
        result: VectorSearchResult,
    ) -> RetrievedChunk:
        return cls(
            chunk_id=result.chunk_id,
            source_id=result.source_id,
            index=result.index,
            text=result.text,
            score=result.score,
            start_char=result.start_char,
            end_char=result.end_char,
            metadata=dict(result.metadata),
        )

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
class RetrievalResult:
    """
    Resultado completo de uma pesquisa semântica.
    """

    query: str
    chunks: list[RetrievedChunk]
    context: str
    total_characters: int
    truncated: bool

    @property
    def found(self) -> bool:
        return bool(self.chunks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "found": self.found,
            "result_count": len(self.chunks),
            "total_characters": self.total_characters,
            "truncated": self.truncated,
            "context": self.context,
            "chunks": [
                chunk.to_dict()
                for chunk in self.chunks
            ],
        }

    def format_report(self) -> str:
        if not self.chunks:
            return (
                f"Consulta: {self.query}\n"
                "Nenhum trecho relevante foi encontrado."
            )

        lines = [
            f"Consulta: {self.query}",
            f"Trechos encontrados: {len(self.chunks)}",
            f"Caracteres no contexto: {self.total_characters}",
            (
                "Contexto reduzido pelo limite: "
                f"{'sim' if self.truncated else 'não'}"
            ),
            "",
        ]

        for position, chunk in enumerate(
            self.chunks,
            start=1,
        ):
            lines.extend(
                [
                    f"--- Resultado {position} ---",
                    f"Fonte: {chunk.source_id}",
                    f"Trecho: {chunk.index}",
                    f"Similaridade: {chunk.score:.4f}",
                    chunk.text,
                    "",
                ]
            )

        return "\n".join(lines).rstrip()


class DocumentRetriever:
    """
    Realiza pesquisa semântica nos documentos indexados.

    Fluxo:

    1. gera o embedding da pergunta;
    2. consulta o banco vetorial;
    3. remove resultados duplicados;
    4. monta um contexto limitado;
    5. retorna fontes e pontuações.
    """

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store: SQLiteVectorStore,
        config: RetrieverConfig | None = None,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.config = config or RetrieverConfig()

    @staticmethod
    def _normalize_query(
        query: str,
    ) -> str:
        if not isinstance(query, str):
            raise RetrievalError(
                "A consulta deve ser uma string."
            )

        normalized = query.replace(
            "\x00",
            "",
        ).strip()

        if not normalized:
            raise RetrievalError(
                "A consulta não pode estar vazia."
            )

        if len(normalized) > 10_000:
            raise RetrievalError(
                "A consulta ultrapassa o limite de 10.000 caracteres."
            )

        return normalized

    @staticmethod
    def _normalize_source_ids(
        source_ids: Sequence[str] | None,
    ) -> list[str] | None:
        if source_ids is None:
            return None

        if isinstance(source_ids, str):
            source_ids = [source_ids]

        normalized: list[str] = []
        seen: set[str] = set()

        for source_id in source_ids:
            value = str(source_id).strip()

            if not value:
                continue

            comparison_value = value.casefold()

            if comparison_value in seen:
                continue

            seen.add(comparison_value)
            normalized.append(value)

        return normalized or None

    @staticmethod
    def _remove_duplicates(
        results: Sequence[VectorSearchResult],
    ) -> list[VectorSearchResult]:
        unique_results: list[VectorSearchResult] = []
        seen_chunk_ids: set[str] = set()
        seen_contents: set[tuple[str, str]] = set()

        for result in results:
            normalized_text = " ".join(
                result.text.casefold().split()
            )

            content_key = (
                result.source_id.casefold(),
                normalized_text,
            )

            if result.chunk_id in seen_chunk_ids:
                continue

            if content_key in seen_contents:
                continue

            seen_chunk_ids.add(
                result.chunk_id
            )

            seen_contents.add(
                content_key
            )

            unique_results.append(
                result
            )

        return unique_results

    @staticmethod
    def _metadata_lines(
        chunk: RetrievedChunk,
    ) -> list[str]:
        metadata = chunk.metadata

        lines = [
            f"Fonte: {chunk.source_id}",
            f"Trecho: {chunk.index}",
            f"Similaridade: {chunk.score:.4f}",
        ]

        file_name = metadata.get(
            "file_name"
        )

        if file_name:
            lines.append(
                f"Arquivo: {file_name}"
            )

        modified_at = metadata.get(
            "modified_at"
        )

        if modified_at:
            lines.append(
                f"Modificado em: {modified_at}"
            )

        sha256 = metadata.get(
            "sha256"
        )

        if sha256:
            lines.append(
                f"SHA-256: {sha256}"
            )

        return lines

    def _format_chunk_context(
        self,
        chunk: RetrievedChunk,
        position: int,
    ) -> str:
        lines = [
            f"[DOCUMENTO {position}]",
        ]

        if self.config.include_metadata:
            lines.extend(
                self._metadata_lines(
                    chunk
                )
            )

        lines.extend(
            [
                "Conteúdo:",
                chunk.text.strip(),
                f"[/DOCUMENTO {position}]",
            ]
        )

        return "\n".join(lines)

    def _build_context(
        self,
        chunks: Sequence[RetrievedChunk],
    ) -> tuple[
        str,
        list[RetrievedChunk],
        bool,
    ]:
        context_parts: list[str] = []
        included_chunks: list[RetrievedChunk] = []

        current_length = 0
        truncated = False

        for position, chunk in enumerate(
            chunks,
            start=1,
        ):
            formatted = self._format_chunk_context(
                chunk,
                position,
            )

            separator_length = (
                2
                if context_parts
                else 0
            )

            available_characters = (
                self.config.max_context_chars
                - current_length
                - separator_length
            )

            if available_characters <= 0:
                truncated = True
                break

            if len(formatted) <= available_characters:
                context_parts.append(
                    formatted
                )

                included_chunks.append(
                    chunk
                )

                current_length += (
                    len(formatted)
                    + separator_length
                )

                continue

            if not context_parts:
                shortened_text = chunk.text[
                    :max(
                        100,
                        available_characters - 250,
                    )
                ].rstrip()

                shortened_chunk = RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    index=chunk.index,
                    text=(
                        shortened_text
                        + "\n...[trecho reduzido]"
                    ),
                    score=chunk.score,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    metadata=dict(chunk.metadata),
                )

                shortened_formatted = (
                    self._format_chunk_context(
                        shortened_chunk,
                        position,
                    )
                )

                context_parts.append(
                    shortened_formatted[
                        :self.config.max_context_chars
                    ]
                )

                included_chunks.append(
                    shortened_chunk
                )

            truncated = True
            break

        context = "\n\n".join(
            context_parts
        )

        return (
            context,
            included_chunks,
            truncated,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> RetrievalResult:
        """
        Pesquisa documentos por significado.
        """

        normalized_query = self._normalize_query(
            query
        )

        selected_top_k = (
            self.config.top_k
            if top_k is None
            else top_k
        )

        if selected_top_k < 1:
            raise RetrievalError(
                "top_k deve ser maior que zero."
            )

        if selected_top_k > 100:
            raise RetrievalError(
                "top_k não pode ser maior que 100."
            )

        selected_minimum_score = (
            self.config.minimum_score
            if minimum_score is None
            else minimum_score
        )

        if (
            selected_minimum_score is not None
            and not -1.0
            <= selected_minimum_score
            <= 1.0
        ):
            raise RetrievalError(
                "minimum_score deve estar entre -1 e 1."
            )

        normalized_source_ids = (
            self._normalize_source_ids(
                source_ids
            )
        )

        query_vector = (
            self.embedding_provider.embed_query(
                normalized_query
            )
        )

        search_results = self.vector_store.search(
            query_vector,
            top_k=min(
                selected_top_k * 2,
                100,
            ),
            minimum_score=selected_minimum_score,
            source_ids=normalized_source_ids,
        )

        unique_results = self._remove_duplicates(
            search_results
        )[:selected_top_k]

        retrieved_chunks = [
            RetrievedChunk.from_search_result(
                result
            )
            for result in unique_results
        ]

        context, included_chunks, truncated = (
            self._build_context(
                retrieved_chunks
            )
        )

        return RetrievalResult(
            query=normalized_query,
            chunks=included_chunks,
            context=context,
            total_characters=len(context),
            truncated=truncated,
        )

    def retrieve_context(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> str:
        """
        Retorna somente o contexto textual para o modelo.
        """

        result = self.retrieve(
            query,
            top_k=top_k,
            minimum_score=minimum_score,
            source_ids=source_ids,
        )

        return result.context

    def has_indexed_documents(
        self,
    ) -> bool:
        return (
            self.vector_store.count_chunks()
            > 0
        )
