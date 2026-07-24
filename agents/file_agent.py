from __future__ import annotations

import hashlib
import os
import tokenize
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable


class FileAgentError(RuntimeError):
    """Erro ao consultar arquivos locais."""


@dataclass(frozen=True, slots=True)
class FileEntry:
    name: str
    path: str
    entry_type: str
    size_bytes: int | None
    modified_at: str

    def format_report(self) -> str:
        size_text = (
            str(self.size_bytes)
            if self.size_bytes is not None
            else "-"
        )

        return (
            f"{self.entry_type:7} | "
            f"{size_text:>10} bytes | "
            f"{self.modified_at} | "
            f"{self.name}"
        )


@dataclass(frozen=True, slots=True)
class DirectoryListing:
    directory_path: str
    entries: tuple[FileEntry, ...]
    truncated: bool
    skipped_entries: int

    def format_report(self) -> str:
        entries_text = (
            "\n".join(
                entry.format_report()
                for entry in self.entries
            )
            if self.entries
            else "(pasta vazia)"
        )

        footer: list[str] = []

        if self.truncated:
            footer.append(
                "A listagem foi reduzida pelo limite de itens."
            )

        if self.skipped_entries:
            footer.append(
                f"Itens ignorados por segurança ou erro: "
                f"{self.skipped_entries}."
            )

        footer_text = (
            "\n\n" + "\n".join(footer)
            if footer
            else ""
        )

        return (
            f"Pasta: {self.directory_path}\n"
            f"Itens exibidos: {len(self.entries)}\n\n"
            f"{entries_text}"
            f"{footer_text}"
        )


@dataclass(frozen=True, slots=True)
class FileInformation:
    file_path: str
    extension: str
    size_bytes: int
    modified_at: str
    sha256: str

    def format_report(self) -> str:
        return (
            f"Arquivo: {self.file_path}\n"
            f"Extensão: {self.extension or '(sem extensão)'}\n"
            f"Tamanho: {self.size_bytes} bytes\n"
            f"Modificado em: {self.modified_at}\n"
            f"SHA-256: {self.sha256}"
        )


@dataclass(frozen=True, slots=True)
class TextFileContent:
    file_path: str
    encoding: str
    source_hash: str
    content: str
    truncated: bool

    def format_report(self) -> str:
        truncation_text = (
            "\n\n[Conteúdo reduzido pelo limite de leitura.]"
            if self.truncated
            else ""
        )

        return (
            f"Arquivo: {self.file_path}\n"
            f"Codificação: {self.encoding}\n"
            f"SHA-256: {self.source_hash}\n\n"
            f"{self.content}"
            f"{truncation_text}"
        )


@dataclass(frozen=True, slots=True)
class TextSearchMatch:
    file_path: str
    line_number: int
    line_text: str

    def format_report(self) -> str:
        return (
            f"{self.file_path}:{self.line_number}: "
            f"{self.line_text}"
        )


@dataclass(frozen=True, slots=True)
class TextSearchResult:
    directory_path: str
    query: str
    matches: tuple[TextSearchMatch, ...]
    scanned_files: int
    skipped_files: int
    truncated: bool

    def format_report(self) -> str:
        matches_text = (
            "\n".join(
                match.format_report()
                for match in self.matches
            )
            if self.matches
            else "(nenhuma ocorrência encontrada)"
        )

        truncation_text = (
            "\nA pesquisa foi interrompida ao atingir "
            "o limite configurado."
            if self.truncated
            else ""
        )

        return (
            f"Pasta: {self.directory_path}\n"
            f"Consulta: {self.query}\n"
            f"Arquivos analisados: {self.scanned_files}\n"
            f"Arquivos ignorados: {self.skipped_files}\n"
            f"Ocorrências: {len(self.matches)}\n\n"
            f"{matches_text}"
            f"{truncation_text}"
        )


class FileAgent:
    """
    Agente de arquivos em modo somente leitura.

    Ele lista pastas, lê texto, calcula metadados e pesquisa conteúdo.
    Não cria, altera, move, renomeia ou apaga arquivos.
    """

    TEXT_EXTENSIONS = {
        ".bat",
        ".c",
        ".cc",
        ".cfg",
        ".conf",
        ".cpp",
        ".cs",
        ".css",
        ".csv",
        ".env.example",
        ".go",
        ".h",
        ".hpp",
        ".htm",
        ".html",
        ".ini",
        ".java",
        ".js",
        ".json",
        ".jsonl",
        ".jsx",
        ".log",
        ".md",
        ".mjs",
        ".ndjson",
        ".php",
        ".ps1",
        ".py",
        ".pyi",
        ".rb",
        ".rs",
        ".scss",
        ".sh",
        ".sql",
        ".toml",
        ".ts",
        ".tsv",
        ".tsx",
        ".txt",
        ".xml",
        ".yaml",
        ".yml",
    }

    IGNORED_DIRECTORY_NAMES = {
        ".git",
        ".idea",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "node_modules",
        "venv",
    }

    def __init__(
        self,
        *,
        allowed_roots: list[Path] | None = None,
        max_read_bytes: int = 2_000_000,
        max_list_entries: int = 1_000,
        max_search_files: int = 5_000,
        max_search_matches: int = 500,
        max_line_chars: int = 500,
    ) -> None:
        home = Path.home()

        self.allowed_roots = (
            allowed_roots
            if allowed_roots is not None
            else [
                home / "Desktop",
                home / "Documents",
                home / "Downloads",
            ]
        )

        self.max_read_bytes = max_read_bytes
        self.max_list_entries = max_list_entries
        self.max_search_files = max_search_files
        self.max_search_matches = max_search_matches
        self.max_line_chars = max_line_chars

    def status(self) -> str:
        return (
            "Agente de arquivos disponível.\n"
            "Capacidades:\n"
            "- listar pastas;\n"
            "- ler arquivos de texto;\n"
            "- consultar tamanho, data e SHA-256;\n"
            "- pesquisar texto em pastas.\n\n"
            "Modo de segurança: somente leitura."
        )

    @staticmethod
    def _format_timestamp(
        timestamp: float,
    ) -> str:
        return datetime.fromtimestamp(
            timestamp
        ).astimezone().isoformat(
            timespec="seconds"
        )

    @staticmethod
    def _sha256_bytes(
        content: bytes,
    ) -> str:
        return hashlib.sha256(
            content
        ).hexdigest()

    def _is_allowed_path(
        self,
        path: Path,
    ) -> bool:
        resolved_path = path.resolve()

        for root in self.allowed_roots:
            try:
                resolved_root = (
                    root
                    .expanduser()
                    .resolve()
                )

            except OSError:
                continue

            if (
                resolved_path == resolved_root
                or resolved_root in resolved_path.parents
            ):
                return True

        return False

    def _resolve_path(
        self,
        value: str,
        *,
        must_exist: bool = True,
    ) -> Path:
        try:
            path = (
                Path(value)
                .expanduser()
                .resolve(
                    strict=must_exist
                )
            )

        except (OSError, RuntimeError) as error:
            raise FileAgentError(
                f"Não foi possível resolver o caminho: {error}"
            ) from error

        if not self._is_allowed_path(path):
            raise FileAgentError(
                "O caminho deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        return path

    def _resolve_file(
        self,
        file_path: str,
    ) -> Path:
        path = self._resolve_path(
            file_path
        )

        if not path.is_file():
            raise FileAgentError(
                "O caminho informado não é um arquivo."
            )

        return path

    def _resolve_directory(
        self,
        directory_path: str,
    ) -> Path:
        path = self._resolve_path(
            directory_path
        )

        if not path.is_dir():
            raise FileAgentError(
                "O caminho informado não é uma pasta."
            )

        return path

    @classmethod
    def _is_supported_text_path(
        cls,
        path: Path,
    ) -> bool:
        suffixes = [
            suffix.casefold()
            for suffix in path.suffixes
        ]

        if not suffixes:
            return False

        if path.name.casefold().endswith(
            ".env.example"
        ):
            return True

        return suffixes[-1] in cls.TEXT_EXTENSIONS

    @staticmethod
    def _appears_binary(
        content: bytes,
    ) -> bool:
        sample = content[:8_192]

        if b"\x00" in sample:
            return True

        if not sample:
            return False

        control_bytes = sum(
            1
            for value in sample
            if value < 9
            or (
                13 < value < 32
            )
        )

        return (
            control_bytes
            / len(sample)
            > 0.10
        )

    @staticmethod
    def _decode_text(
        path: Path,
        content: bytes,
    ) -> tuple[str, str]:
        if path.suffix.casefold() in {
            ".py",
            ".pyi",
        }:
            try:
                with tokenize.open(path) as source_file:
                    return (
                        source_file.read(),
                        source_file.encoding,
                    )

            except (OSError, UnicodeError, SyntaxError):
                pass

        for encoding in (
            "utf-8-sig",
            "utf-8",
            "cp1252",
        ):
            try:
                return (
                    content.decode(encoding),
                    encoding,
                )

            except UnicodeDecodeError:
                continue

        return (
            content.decode(
                "utf-8",
                errors="replace",
            ),
            "utf-8 com substituição",
        )

    def list_directory(
        self,
        directory_path: str,
        *,
        include_hidden: bool = False,
        max_entries: int | None = None,
    ) -> DirectoryListing:
        directory = self._resolve_directory(
            directory_path
        )

        limit = (
            self.max_list_entries
            if max_entries is None
            else max_entries
        )

        if limit <= 0:
            raise FileAgentError(
                "O limite de itens deve ser maior que zero."
            )

        entries: list[FileEntry] = []
        skipped_entries = 0
        truncated = False

        try:
            iterator = directory.iterdir()

            for candidate in iterator:
                if (
                    not include_hidden
                    and candidate.name.startswith(".")
                ):
                    continue

                try:
                    resolved_candidate = (
                        candidate.resolve()
                    )

                    if not self._is_allowed_path(
                        resolved_candidate
                    ):
                        skipped_entries += 1
                        continue

                    stat_result = (
                        resolved_candidate.stat()
                    )

                    if resolved_candidate.is_dir():
                        entry_type = "pasta"
                        size_bytes: int | None = None

                    elif resolved_candidate.is_file():
                        entry_type = "arquivo"
                        size_bytes = stat_result.st_size

                    else:
                        entry_type = "outro"
                        size_bytes = None

                    entries.append(
                        FileEntry(
                            name=candidate.name,
                            path=str(
                                resolved_candidate
                            ),
                            entry_type=entry_type,
                            size_bytes=size_bytes,
                            modified_at=self._format_timestamp(
                                stat_result.st_mtime
                            ),
                        )
                    )

                    if len(entries) >= limit:
                        truncated = True
                        break

                except OSError:
                    skipped_entries += 1

        except OSError as error:
            raise FileAgentError(
                f"Não foi possível listar a pasta: {error}"
            ) from error

        entries.sort(
            key=lambda entry: (
                entry.entry_type != "pasta",
                entry.name.casefold(),
            )
        )

        return DirectoryListing(
            directory_path=str(directory),
            entries=tuple(entries),
            truncated=truncated,
            skipped_entries=skipped_entries,
        )

    def file_information(
        self,
        file_path: str,
    ) -> FileInformation:
        path = self._resolve_file(
            file_path
        )

        try:
            stat_result = path.stat()

            digest = hashlib.sha256()

            with path.open("rb") as source_file:
                for block in iter(
                    lambda: source_file.read(
                        1024 * 1024
                    ),
                    b"",
                ):
                    digest.update(block)

        except OSError as error:
            raise FileAgentError(
                f"Não foi possível consultar o arquivo: {error}"
            ) from error

        return FileInformation(
            file_path=str(path),
            extension=path.suffix.casefold(),
            size_bytes=stat_result.st_size,
            modified_at=self._format_timestamp(
                stat_result.st_mtime
            ),
            sha256=digest.hexdigest(),
        )

    def read_text_file(
        self,
        file_path: str,
        *,
        max_bytes: int | None = None,
    ) -> TextFileContent:
        path = self._resolve_file(
            file_path
        )

        if not self._is_supported_text_path(path):
            raise FileAgentError(
                "A extensão do arquivo não está na lista "
                "de formatos de texto permitidos."
            )

        limit = (
            self.max_read_bytes
            if max_bytes is None
            else max_bytes
        )

        if limit <= 0:
            raise FileAgentError(
                "O limite de leitura deve ser maior que zero."
            )

        try:
            with path.open("rb") as source_file:
                content = source_file.read(
                    limit + 1
                )

        except OSError as error:
            raise FileAgentError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error

        if self._appears_binary(content):
            raise FileAgentError(
                "O arquivo parece conter dados binários."
            )

        truncated = len(content) > limit
        visible_content = content[:limit]

        text, encoding = self._decode_text(
            path,
            visible_content,
        )

        return TextFileContent(
            file_path=str(path),
            encoding=encoding,
            source_hash=self._sha256_bytes(
                visible_content
            ),
            content=text,
            truncated=truncated,
        )

    def _iter_search_files(
        self,
        directory: Path,
        *,
        recursive: bool,
    ) -> Iterable[Path]:
        if not recursive:
            candidates = directory.iterdir()

        else:
            candidates = directory.rglob("*")

        for candidate in candidates:
            try:
                if not candidate.is_file():
                    continue

                if any(
                    parent.name.casefold()
                    in self.IGNORED_DIRECTORY_NAMES
                    for parent in candidate.parents
                    if parent != directory
                ):
                    continue

                resolved_candidate = (
                    candidate.resolve()
                )

                if not self._is_allowed_path(
                    resolved_candidate
                ):
                    continue

                if not self._is_supported_text_path(
                    resolved_candidate
                ):
                    continue

                yield resolved_candidate

            except OSError:
                continue

    def search_text(
        self,
        directory_path: str,
        query: str,
        *,
        recursive: bool = True,
        case_sensitive: bool = False,
    ) -> TextSearchResult:
        directory = self._resolve_directory(
            directory_path
        )

        query = query.strip()

        if not query:
            raise FileAgentError(
                "O texto da pesquisa não pode estar vazio."
            )

        needle = (
            query
            if case_sensitive
            else query.casefold()
        )

        matches: list[TextSearchMatch] = []
        scanned_files = 0
        skipped_files = 0
        truncated = False

        try:
            candidates = self._iter_search_files(
                directory,
                recursive=recursive,
            )

            for path in candidates:
                if scanned_files >= self.max_search_files:
                    truncated = True
                    break

                try:
                    stat_result = path.stat()

                    if stat_result.st_size > self.max_read_bytes:
                        skipped_files += 1
                        continue

                    content = path.read_bytes()

                    if self._appears_binary(content):
                        skipped_files += 1
                        continue

                    text, _ = self._decode_text(
                        path,
                        content,
                    )

                except (OSError, UnicodeError):
                    skipped_files += 1
                    continue

                scanned_files += 1

                for line_number, line in enumerate(
                    text.splitlines(),
                    start=1,
                ):
                    haystack = (
                        line
                        if case_sensitive
                        else line.casefold()
                    )

                    if needle not in haystack:
                        continue

                    line_text = line.strip()

                    if len(line_text) > self.max_line_chars:
                        line_text = (
                            line_text[
                                : self.max_line_chars
                            ]
                            + "..."
                        )

                    matches.append(
                        TextSearchMatch(
                            file_path=str(path),
                            line_number=line_number,
                            line_text=line_text,
                        )
                    )

                    if (
                        len(matches)
                        >= self.max_search_matches
                    ):
                        truncated = True
                        break

                if truncated:
                    break

        except OSError as error:
            raise FileAgentError(
                f"Não foi possível pesquisar a pasta: {error}"
            ) from error

        return TextSearchResult(
            directory_path=str(directory),
            query=query,
            matches=tuple(matches),
            scanned_files=scanned_files,
            skipped_files=skipped_files,
            truncated=truncated,
        )