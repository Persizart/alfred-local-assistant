from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable

from rag.chunker import DocumentChunk, TextChunker
from rag.embeddings import EmbeddingProvider
from rag.vector_store import SQLiteVectorStore


class IndexingError(RuntimeError):
    """Erro ocorrido durante a indexação de documentos."""


@dataclass(frozen=True, slots=True)
class IndexerConfig:
    """
    Configurações do indexador de documentos.

    max_file_bytes:
        Tamanho máximo permitido para um arquivo individual.

    max_files_per_directory:
        Número máximo de arquivos processados em uma pasta.

    recursive:
        Define se subpastas também serão analisadas.

    supported_extensions:
        Extensões de arquivos de texto aceitas.
    """

    max_file_bytes: int = 10 * 1024 * 1024
    max_files_per_directory: int = 5_000
    recursive: bool = True

    supported_extensions: frozenset[str] = frozenset(
        {
            ".txt",
            ".md",
            ".markdown",
            ".rst",
            ".py",
            ".pyw",
            ".json",
            ".jsonl",
            ".csv",
            ".tsv",
            ".yaml",
            ".yml",
            ".toml",
            ".ini",
            ".cfg",
            ".conf",
            ".log",
            ".xml",
            ".html",
            ".htm",
            ".css",
            ".scss",
            ".js",
            ".jsx",
            ".ts",
            ".tsx",
            ".sql",
            ".ps1",
            ".bat",
            ".cmd",
            ".sh",
            ".java",
            ".c",
            ".h",
            ".cpp",
            ".hpp",
            ".cs",
            ".go",
            ".rs",
            ".php",
            ".rb",
            ".lua",
            ".dockerfile",
        }
    )

    ignored_directory_names: frozenset[str] = frozenset(
        {
            ".git",
            ".hg",
            ".svn",
            ".idea",
            ".vscode",
            ".venv",
            "venv",
            "env",
            "__pycache__",
            "node_modules",
            "dist",
            "build",
            "coverage",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
        }
    )

    def __post_init__(self) -> None:
        if self.max_file_bytes < 1:
            raise IndexingError(
                "max_file_bytes deve ser maior que zero."
            )

        if self.max_files_per_directory < 1:
            raise IndexingError(
                "max_files_per_directory deve ser maior que zero."
            )

        if not self.supported_extensions:
            raise IndexingError(
                "A lista de extensões suportadas não pode estar vazia."
            )


@dataclass(frozen=True, slots=True)
class FileIndexResult:
    """Resultado da indexação de um único arquivo."""

    source_id: str
    file_path: str
    file_hash: str
    encoding: str
    character_count: int
    chunk_count: int
    indexed_count: int
    replaced_existing: bool
    message: str

    @property
    def completed(self) -> bool:
        return self.indexed_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "encoding": self.encoding,
            "character_count": self.character_count,
            "chunk_count": self.chunk_count,
            "indexed_count": self.indexed_count,
            "replaced_existing": self.replaced_existing,
            "completed": self.completed,
            "message": self.message,
        }

    def format_report(self) -> str:
        return (
            f"Arquivo: {self.file_path}\n"
            f"Identificador: {self.source_id}\n"
            f"SHA-256: {self.file_hash}\n"
            f"Codificação: {self.encoding}\n"
            f"Caracteres: {self.character_count}\n"
            f"Trechos criados: {self.chunk_count}\n"
            f"Trechos indexados: {self.indexed_count}\n"
            f"Índice anterior substituído: "
            f"{'sim' if self.replaced_existing else 'não'}\n"
            f"Resultado: {self.message}"
        )


@dataclass(frozen=True, slots=True)
class IndexingFailure:
    """Arquivo que não pôde ser indexado."""

    file_path: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "file_path": self.file_path,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DirectoryIndexResult:
    """Resultado da indexação de uma pasta."""

    directory_path: str
    discovered_files: int
    indexed_files: int
    skipped_files: int
    indexed_chunks: int
    results: list[FileIndexResult] = field(
        default_factory=list
    )
    failures: list[IndexingFailure] = field(
        default_factory=list
    )

    @property
    def completed(self) -> bool:
        return self.indexed_files > 0 and not self.failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory_path": self.directory_path,
            "discovered_files": self.discovered_files,
            "indexed_files": self.indexed_files,
            "skipped_files": self.skipped_files,
            "indexed_chunks": self.indexed_chunks,
            "completed": self.completed,
            "results": [
                result.to_dict()
                for result in self.results
            ],
            "failures": [
                failure.to_dict()
                for failure in self.failures
            ],
        }

    def format_report(self) -> str:
        lines = [
            f"Pasta: {self.directory_path}",
            f"Arquivos encontrados: {self.discovered_files}",
            f"Arquivos indexados: {self.indexed_files}",
            f"Arquivos ignorados: {self.skipped_files}",
            f"Trechos indexados: {self.indexed_chunks}",
            f"Falhas: {len(self.failures)}",
        ]

        if self.failures:
            lines.append("")
            lines.append("Arquivos com falha:")

            for failure in self.failures[:20]:
                lines.append(
                    f"- {failure.file_path}: {failure.reason}"
                )

            remaining = len(self.failures) - 20

            if remaining > 0:
                lines.append(
                    f"- ... e mais {remaining} falhas."
                )

        return "\n".join(lines)


class DocumentIndexer:
    """
    Responsável por:

    1. ler arquivos de texto;
    2. dividir o conteúdo em trechos;
    3. gerar embeddings;
    4. salvar os vetores no SQLiteVectorStore.
    """

    _encoding_candidates = (
        "utf-8",
        "utf-8-sig",
        "cp1252",
        "latin-1",
    )

    def __init__(
        self,
        *,
        chunker: TextChunker,
        embedding_provider: EmbeddingProvider,
        vector_store: SQLiteVectorStore,
        config: IndexerConfig | None = None,
    ) -> None:
        self.chunker = chunker
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        self.config = config or IndexerConfig()

    @staticmethod
    def _resolve_existing_path(
        path_value: str | Path,
    ) -> Path:
        try:
            path = Path(
                path_value
            ).expanduser().resolve(
                strict=True
            )

        except FileNotFoundError as error:
            raise IndexingError(
                f"O caminho não existe: {path_value}"
            ) from error

        except OSError as error:
            raise IndexingError(
                f"Não foi possível acessar o caminho: {error}"
            ) from error

        return path

    @staticmethod
    def _calculate_hash(
        content: bytes,
    ) -> str:
        return hashlib.sha256(
            content
        ).hexdigest()

    @staticmethod
    def _modified_at(
        file_path: Path,
    ) -> str:
        try:
            timestamp = file_path.stat().st_mtime

        except OSError as error:
            raise IndexingError(
                "Não foi possível consultar a data de modificação "
                f"do arquivo: {error}"
            ) from error

        return datetime.fromtimestamp(
            timestamp,
            tz=UTC,
        ).isoformat(
            timespec="seconds"
        )

    def is_supported_file(
        self,
        file_path: str | Path,
    ) -> bool:
        path = Path(file_path)

        if not path.is_file():
            return False

        filename = path.name.casefold()

        if filename == "dockerfile":
            return True

        return (
            path.suffix.casefold()
            in self.config.supported_extensions
        )

    def _read_file_bytes(
        self,
        file_path: Path,
    ) -> bytes:
        try:
            file_size = file_path.stat().st_size

        except OSError as error:
            raise IndexingError(
                f"Não foi possível consultar o arquivo: {error}"
            ) from error

        if file_size > self.config.max_file_bytes:
            raise IndexingError(
                "O arquivo ultrapassa o limite permitido de "
                f"{self.config.max_file_bytes} bytes."
            )

        try:
            content = file_path.read_bytes()

        except PermissionError as error:
            raise IndexingError(
                "Permissão negada ao ler o arquivo."
            ) from error

        except OSError as error:
            raise IndexingError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error

        if b"\x00" in content:
            raise IndexingError(
                "O arquivo parece ser binário e não será indexado."
            )

        return content

    def _decode_text(
        self,
        content: bytes,
    ) -> tuple[str, str]:
        if not content:
            return "", "utf-8"

        for encoding in self._encoding_candidates:
            try:
                decoded = content.decode(
                    encoding
                )

            except UnicodeDecodeError:
                continue

            return decoded, encoding

        raise IndexingError(
            "Não foi possível identificar a codificação do arquivo."
        )

    def _build_metadata(
        self,
        *,
        file_path: Path,
        file_hash: str,
        encoding: str,
        file_size: int,
    ) -> dict[str, Any]:
        return {
            "source_type": "file",
            "file_path": str(file_path),
            "file_name": file_path.name,
            "extension": file_path.suffix.casefold(),
            "size_bytes": file_size,
            "modified_at": self._modified_at(
                file_path
            ),
            "sha256": file_hash,
            "encoding": encoding,
        }

    def _source_exists(
        self,
        source_id: str,
    ) -> bool:
        return any(
            source.source_id == source_id
            for source in self.vector_store.list_sources()
        )

    def index_file(
        self,
        file_path: str | Path,
    ) -> FileIndexResult:
        """
        Indexa um único arquivo.

        O conteúdo anterior do mesmo arquivo é substituído para impedir
        que trechos antigos permaneçam no banco.
        """

        resolved_path = self._resolve_existing_path(
            file_path
        )

        if not resolved_path.is_file():
            raise IndexingError(
                f"O caminho não é um arquivo: {resolved_path}"
            )

        if not self.is_supported_file(
            resolved_path
        ):
            raise IndexingError(
                "O tipo do arquivo não é suportado pelo indexador: "
                f"{resolved_path.suffix or resolved_path.name}"
            )

        raw_content = self._read_file_bytes(
            resolved_path
        )

        file_hash = self._calculate_hash(
            raw_content
        )

        text, encoding = self._decode_text(
            raw_content
        )

        source_id = str(
            resolved_path
        )

        replaced_existing = self._source_exists(
            source_id
        )

        if not text.strip():
            removed_count = self.vector_store.delete_source(
                source_id
            )

            return FileIndexResult(
                source_id=source_id,
                file_path=str(resolved_path),
                file_hash=file_hash,
                encoding=encoding,
                character_count=0,
                chunk_count=0,
                indexed_count=0,
                replaced_existing=removed_count > 0,
                message=(
                    "O arquivo está vazio. Nenhum trecho foi indexado."
                ),
            )

        metadata = self._build_metadata(
            file_path=resolved_path,
            file_hash=file_hash,
            encoding=encoding,
            file_size=len(raw_content),
        )

        chunks = self.chunker.chunk_text(
            text,
            source_id=source_id,
            metadata=metadata,
        )

        if not chunks:
            raise IndexingError(
                "Nenhum trecho útil foi produzido para o arquivo."
            )

        vectors = self.embedding_provider.embed_documents(
            [
                chunk.text
                for chunk in chunks
            ]
        )

        if len(vectors) != len(chunks):
            raise IndexingError(
                "O número de embeddings gerados não corresponde "
                "ao número de trechos."
            )

        indexed_count = self.vector_store.upsert_chunks(
            chunks,
            vectors,
            model=self.embedding_provider.model_name,
            replace_sources=True,
        )

        return FileIndexResult(
            source_id=source_id,
            file_path=str(resolved_path),
            file_hash=file_hash,
            encoding=encoding,
            character_count=len(text),
            chunk_count=len(chunks),
            indexed_count=indexed_count,
            replaced_existing=replaced_existing,
            message="Arquivo indexado com sucesso.",
        )

    def _directory_iterator(
        self,
        directory_path: Path,
    ) -> Iterable[Path]:
        if self.config.recursive:
            iterator = directory_path.rglob("*")

        else:
            iterator = directory_path.glob("*")

        for path in iterator:
            try:
                relative_parts = path.relative_to(
                    directory_path
                ).parts

            except ValueError:
                continue

            if any(
                part.casefold()
                in self.config.ignored_directory_names
                for part in relative_parts[:-1]
            ):
                continue

            yield path

    def discover_files(
        self,
        directory_path: str | Path,
    ) -> list[Path]:
        """
        Localiza arquivos suportados dentro de uma pasta.
        """

        resolved_directory = self._resolve_existing_path(
            directory_path
        )

        if not resolved_directory.is_dir():
            raise IndexingError(
                f"O caminho não é uma pasta: {resolved_directory}"
            )

        discovered: list[Path] = []
        seen_paths: set[Path] = set()

        for candidate in self._directory_iterator(
            resolved_directory
        ):
            if len(discovered) >= (
                self.config.max_files_per_directory
            ):
                raise IndexingError(
                    "A pasta ultrapassa o limite de "
                    f"{self.config.max_files_per_directory} arquivos."
                )

            try:
                resolved_candidate = candidate.resolve(
                    strict=True
                )

            except (
                FileNotFoundError,
                OSError,
            ):
                continue

            if resolved_candidate in seen_paths:
                continue

            if not self.is_supported_file(
                resolved_candidate
            ):
                continue

            seen_paths.add(
                resolved_candidate
            )

            discovered.append(
                resolved_candidate
            )

        return sorted(
            discovered,
            key=lambda item: str(item).casefold(),
        )

    def index_directory(
        self,
        directory_path: str | Path,
    ) -> DirectoryIndexResult:
        """
        Indexa todos os arquivos suportados de uma pasta.

        Uma falha individual não interrompe a indexação dos outros
        documentos.
        """

        resolved_directory = self._resolve_existing_path(
            directory_path
        )

        if not resolved_directory.is_dir():
            raise IndexingError(
                f"O caminho não é uma pasta: {resolved_directory}"
            )

        files = self.discover_files(
            resolved_directory
        )

        results: list[FileIndexResult] = []
        failures: list[IndexingFailure] = []

        indexed_chunks = 0
        skipped_files = 0

        for file_path in files:
            try:
                result = self.index_file(
                    file_path
                )

            except (
                IndexingError,
                OSError,
                ValueError,
            ) as error:
                failures.append(
                    IndexingFailure(
                        file_path=str(file_path),
                        reason=str(error),
                    )
                )

                continue

            results.append(
                result
            )

            indexed_chunks += result.indexed_count

            if result.indexed_count == 0:
                skipped_files += 1

        return DirectoryIndexResult(
            directory_path=str(resolved_directory),
            discovered_files=len(files),
            indexed_files=sum(
                1
                for result in results
                if result.indexed_count > 0
            ),
            skipped_files=skipped_files,
            indexed_chunks=indexed_chunks,
            results=results,
            failures=failures,
        )

    def remove_file(
        self,
        file_path: str | Path,
    ) -> int:
        """
        Remove do índice todos os trechos associados a um arquivo.
        """

        path = Path(
            file_path
        ).expanduser()

        try:
            source_id = str(
                path.resolve(
                    strict=False
                )
            )

        except OSError as error:
            raise IndexingError(
                f"Não foi possível resolver o caminho: {error}"
            ) from error

        return self.vector_store.delete_source(
            source_id
        )

    def list_indexed_sources(
        self,
    ) -> str:
        sources = self.vector_store.list_sources()

        if not sources:
            return "Nenhum documento está indexado."

        lines = [
            f"Documentos indexados: {len(sources)}",
            "",
        ]

        for source in sources:
            lines.append(
                f"- {source.source_id} "
                f"({source.chunk_count} trechos)"
            )

        return "\n".join(lines)
