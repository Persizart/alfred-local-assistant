from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pytest

from rag.chunker import (
    ChunkingConfig,
    ChunkingError,
    DocumentChunk,
    TextChunker,
)
from rag.indexer import (
    DocumentIndexer,
    IndexerConfig,
)
from rag.retriever import (
    DocumentRetriever,
    RetrieverConfig,
)
from rag.vector_store import (
    SQLiteVectorStore,
    VectorStoreError,
)


class FakeEmbeddingProvider:
    """
    Provedor simples usado somente nos testes.

    Não acessa o Ollama e não baixa nenhum modelo.
    """

    @property
    def model_name(self) -> str:
        return "fake-embedding-model"

    @staticmethod
    def _embed_text(
        text: str,
    ) -> list[float]:
        normalized = text.casefold()

        return [
            float(normalized.count("python") + 1),
            float(normalized.count("alfred") + 1),
            float(normalized.count("segurança") + 1),
            float(normalized.count("documento") + 1),
        ]

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]:
        return [
            self._embed_text(text)
            for text in texts
        ]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        return self._embed_text(text)


@pytest.fixture
def chunker() -> TextChunker:
    return TextChunker(
        ChunkingConfig(
            chunk_size_chars=300,
            overlap_chars=50,
            min_chunk_chars=30,
        )
    )


@pytest.fixture
def vector_store(
    tmp_path: Path,
) -> SQLiteVectorStore:
    return SQLiteVectorStore(
        tmp_path / "test_vectors.db",
        collection="test_documents",
    )


@pytest.fixture
def embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


def test_chunking_config_rejects_invalid_overlap() -> None:
    with pytest.raises(
        ChunkingError
    ):
        ChunkingConfig(
            chunk_size_chars=300,
            overlap_chars=300,
        )


def test_chunker_returns_empty_list_for_empty_text(
    chunker: TextChunker,
) -> None:
    result = chunker.chunk_text(
        "   \n\n   ",
        source_id="empty.txt",
    )

    assert result == []


def test_chunker_creates_reproducible_chunks(
    chunker: TextChunker,
) -> None:
    text = (
        "Python é uma linguagem de programação. "
        "O Alfred usa Python para organizar suas ferramentas.\n\n"
        "O sistema também possui mecanismos de segurança. "
        "Os comandos perigosos precisam de autorização.\n\n"
        "Documentos podem ser divididos em pequenos trechos "
        "para permitir pesquisas semânticas."
    )

    first_result = chunker.chunk_text(
        text,
        source_id="documento.txt",
        metadata={
            "category": "test",
        },
    )

    second_result = chunker.chunk_text(
        text,
        source_id="documento.txt",
        metadata={
            "category": "test",
        },
    )

    assert first_result
    assert len(first_result) == len(
        second_result
    )

    assert [
        chunk.chunk_id
        for chunk in first_result
    ] == [
        chunk.chunk_id
        for chunk in second_result
    ]

    assert all(
        chunk.source_id == "documento.txt"
        for chunk in first_result
    )

    assert all(
        chunk.metadata["category"] == "test"
        for chunk in first_result
    )


def test_vector_store_upsert_and_count(
    vector_store: SQLiteVectorStore,
) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="chunk-1",
            source_id="arquivo.txt",
            index=0,
            text="Alfred trabalha com Python.",
            start_char=0,
            end_char=28,
            metadata={
                "file_name": "arquivo.txt",
            },
        ),
        DocumentChunk(
            chunk_id="chunk-2",
            source_id="arquivo.txt",
            index=1,
            text="O sistema possui segurança.",
            start_char=29,
            end_char=56,
            metadata={
                "file_name": "arquivo.txt",
            },
        ),
    ]

    inserted = vector_store.upsert_chunks(
        chunks,
        [
            [2.0, 2.0, 1.0, 1.0],
            [1.0, 1.0, 2.0, 1.0],
        ],
        model="fake-embedding-model",
        replace_sources=True,
    )

    assert inserted == 2
    assert vector_store.count_chunks() == 2

    sources = vector_store.list_sources()

    assert len(sources) == 1
    assert sources[0].source_id == "arquivo.txt"
    assert sources[0].chunk_count == 2


def test_vector_store_search_returns_best_match(
    vector_store: SQLiteVectorStore,
) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="python",
            source_id="python.txt",
            index=0,
            text="Python e Alfred.",
            start_char=0,
            end_char=16,
        ),
        DocumentChunk(
            chunk_id="security",
            source_id="security.txt",
            index=0,
            text="Segurança de documentos.",
            start_char=0,
            end_char=24,
        ),
    ]

    vector_store.upsert_chunks(
        chunks,
        [
            [4.0, 4.0, 1.0, 1.0],
            [1.0, 1.0, 4.0, 3.0],
        ],
        model="fake-embedding-model",
        replace_sources=True,
    )

    results = vector_store.search(
        [4.0, 4.0, 1.0, 1.0],
        top_k=1,
    )

    assert len(results) == 1
    assert results[0].chunk_id == "python"
    assert results[0].score > 0.99


def test_vector_store_rejects_changed_dimensions(
    vector_store: SQLiteVectorStore,
) -> None:
    chunk = DocumentChunk(
        chunk_id="chunk",
        source_id="arquivo.txt",
        index=0,
        text="Conteúdo",
        start_char=0,
        end_char=8,
    )

    vector_store.upsert_chunks(
        [chunk],
        [[1.0, 2.0, 3.0, 4.0]],
        model="fake-embedding-model",
    )

    with pytest.raises(
        VectorStoreError
    ):
        vector_store.search(
            [1.0, 2.0],
        )


def test_indexer_indexes_text_file(
    tmp_path: Path,
    chunker: TextChunker,
    vector_store: SQLiteVectorStore,
    embedding_provider: FakeEmbeddingProvider,
) -> None:
    file_path = (
        tmp_path
        / "alfred_document.txt"
    )

    file_path.write_text(
        (
            "Alfred é um assistente pessoal local escrito em Python.\n\n"
            "Ele possui ferramentas de segurança e memória."
        ),
        encoding="utf-8",
    )

    indexer = DocumentIndexer(
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        config=IndexerConfig(
            max_file_bytes=1024 * 1024,
            max_files_per_directory=100,
        ),
    )

    result = indexer.index_file(
        file_path
    )

    assert result.completed
    assert result.indexed_count > 0
    assert result.chunk_count > 0
    assert result.file_hash
    assert vector_store.count_chunks() == (
        result.indexed_count
    )


def test_indexer_replaces_old_file_chunks(
    tmp_path: Path,
    chunker: TextChunker,
    vector_store: SQLiteVectorStore,
    embedding_provider: FakeEmbeddingProvider,
) -> None:
    file_path = (
        tmp_path
        / "documento.txt"
    )

    indexer = DocumentIndexer(
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    file_path.write_text(
        "Primeira versão do documento sobre Python.",
        encoding="utf-8",
    )

    first_result = indexer.index_file(
        file_path
    )

    first_count = vector_store.count_chunks()

    file_path.write_text(
        (
            "Segunda versão do documento sobre Alfred, "
            "segurança e documentos."
        ),
        encoding="utf-8",
    )

    second_result = indexer.index_file(
        file_path
    )

    second_count = vector_store.count_chunks()

    assert first_result.indexed_count > 0
    assert second_result.indexed_count > 0
    assert second_result.replaced_existing
    assert second_count == (
        second_result.indexed_count
    )
    assert second_count <= (
        first_count
        + second_result.indexed_count
    )


def test_retriever_finds_relevant_document(
    tmp_path: Path,
    chunker: TextChunker,
    vector_store: SQLiteVectorStore,
    embedding_provider: FakeEmbeddingProvider,
) -> None:
    python_file = (
        tmp_path
        / "python.txt"
    )

    security_file = (
        tmp_path
        / "security.txt"
    )

    python_file.write_text(
        (
            "O Alfred foi desenvolvido em Python. "
            "Python é usado nas ferramentas do assistente."
        ),
        encoding="utf-8",
    )

    security_file.write_text(
        (
            "A segurança exige confirmação antes da execução "
            "de comandos perigosos."
        ),
        encoding="utf-8",
    )

    indexer = DocumentIndexer(
        chunker=chunker,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    indexer.index_file(
        python_file
    )

    indexer.index_file(
        security_file
    )

    retriever = DocumentRetriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        config=RetrieverConfig(
            top_k=2,
            minimum_score=None,
            max_context_chars=3000,
        ),
    )

    result = retriever.retrieve(
        "Qual documento fala sobre Python e Alfred?"
    )

    assert result.found
    assert result.chunks
    assert "python.txt" in (
        result.chunks[0].source_id.casefold()
    )
    assert "Python" in result.context


def test_retriever_returns_empty_result_for_empty_store(
    vector_store: SQLiteVectorStore,
    embedding_provider: FakeEmbeddingProvider,
) -> None:
    retriever = DocumentRetriever(
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )

    result = retriever.retrieve(
        "Existe algum documento?"
    )

    assert not result.found
    assert result.chunks == []
    assert result.context == ""


def test_delete_source_removes_all_chunks(
    vector_store: SQLiteVectorStore,
) -> None:
    chunks = [
        DocumentChunk(
            chunk_id="one",
            source_id="delete.txt",
            index=0,
            text="Primeiro trecho.",
            start_char=0,
            end_char=16,
        ),
        DocumentChunk(
            chunk_id="two",
            source_id="delete.txt",
            index=1,
            text="Segundo trecho.",
            start_char=17,
            end_char=32,
        ),
    ]

    vector_store.upsert_chunks(
        chunks,
        [
            [1.0, 2.0, 1.0, 1.0],
            [1.0, 1.0, 2.0, 1.0],
        ],
        model="fake-embedding-model",
    )

    deleted = vector_store.delete_source(
        "delete.txt"
    )

    assert deleted == 2
    assert vector_store.count_chunks() == 0