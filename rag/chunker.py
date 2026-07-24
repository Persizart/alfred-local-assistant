from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


class ChunkingError(ValueError):
    """Erro ocorrido durante a divisão de um documento."""


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """
    Configurações usadas para dividir documentos em trechos menores.

    chunk_size_chars:
        Tamanho máximo aproximado de cada trecho.

    overlap_chars:
        Quantidade de caracteres compartilhados entre trechos consecutivos.

    min_chunk_chars:
        Trechos menores que esse valor podem ser unidos ao trecho anterior.
    """

    chunk_size_chars: int = 1600
    overlap_chars: int = 250
    min_chunk_chars: int = 80

    def __post_init__(self) -> None:
        if self.chunk_size_chars < 200:
            raise ChunkingError(
                "chunk_size_chars deve ser igual ou maior que 200."
            )

        if self.overlap_chars < 0:
            raise ChunkingError(
                "overlap_chars não pode ser negativo."
            )

        if self.overlap_chars >= self.chunk_size_chars:
            raise ChunkingError(
                "overlap_chars deve ser menor que chunk_size_chars."
            )

        if self.min_chunk_chars < 1:
            raise ChunkingError(
                "min_chunk_chars deve ser maior que zero."
            )

        if self.min_chunk_chars > self.chunk_size_chars:
            raise ChunkingError(
                "min_chunk_chars não pode ser maior que chunk_size_chars."
            )


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """
    Representa um trecho extraído de um documento.

    chunk_id:
        Identificador único e reproduzível do trecho.

    source_id:
        Identificador do documento original, normalmente o caminho do arquivo.

    index:
        Posição do trecho dentro do documento.

    text:
        Conteúdo textual do trecho.

    start_char / end_char:
        Posição do trecho dentro do texto normalizado.

    metadata:
        Informações adicionais sobre o arquivo ou documento.
    """

    chunk_id: str
    source_id: str
    index: int
    text: str
    start_char: int
    end_char: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "index": self.index,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "length": self.length,
            "metadata": dict(self.metadata),
        }


class TextChunker:
    """
    Divide textos em trechos adequados para embeddings e recuperação RAG.

    O algoritmo tenta terminar cada trecho em uma separação natural:

    1. parágrafo;
    2. quebra de linha;
    3. final de frase;
    4. espaço entre palavras;
    5. corte rígido, apenas quando necessário.
    """

    _sentence_boundary_pattern = re.compile(
        r"[.!?](?:[\"')\]]+)?\s+"
    )

    def __init__(
        self,
        config: ChunkingConfig | None = None,
    ) -> None:
        self.config = config or ChunkingConfig()

    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normaliza quebras de linha e remove espaços desnecessários,
        preservando a separação entre parágrafos.
        """

        if not isinstance(text, str):
            raise ChunkingError(
                "O conteúdo do documento deve ser uma string."
            )

        normalized = text.replace("\r\n", "\n")
        normalized = normalized.replace("\r", "\n")
        normalized = normalized.replace("\x00", "")

        lines = [
            line.rstrip()
            for line in normalized.split("\n")
        ]

        normalized = "\n".join(lines)
        normalized = re.sub(
            r"\n{3,}",
            "\n\n",
            normalized,
        )

        return normalized.strip()

    @staticmethod
    def _build_chunk_id(
        source_id: str,
        index: int,
        text: str,
    ) -> str:
        payload = (
            f"{source_id}\n"
            f"{index}\n"
            f"{text}"
        ).encode(
            "utf-8",
            errors="replace",
        )

        return hashlib.sha256(payload).hexdigest()

    @staticmethod
    def _skip_leading_whitespace(
        text: str,
        position: int,
    ) -> int:
        while (
            position < len(text)
            and text[position].isspace()
        ):
            position += 1

        return position

    @staticmethod
    def _trim_end_whitespace(
        text: str,
        position: int,
        minimum: int,
    ) -> int:
        while (
            position > minimum
            and text[position - 1].isspace()
        ):
            position -= 1

        return position

    def _find_natural_end(
        self,
        text: str,
        start: int,
    ) -> int:
        maximum_end = min(
            start + self.config.chunk_size_chars,
            len(text),
        )

        if maximum_end >= len(text):
            return len(text)

        minimum_end = start + int(
            self.config.chunk_size_chars * 0.60
        )

        search_area = text[
            minimum_end:maximum_end
        ]

        paragraph_position = search_area.rfind("\n\n")

        if paragraph_position >= 0:
            return minimum_end + paragraph_position

        newline_position = search_area.rfind("\n")

        if newline_position >= 0:
            return minimum_end + newline_position

        sentence_ends = list(
            self._sentence_boundary_pattern.finditer(
                search_area
            )
        )

        if sentence_ends:
            return (
                minimum_end
                + sentence_ends[-1].end()
            )

        space_position = search_area.rfind(" ")

        if space_position >= 0:
            return minimum_end + space_position

        return maximum_end

    def _merge_small_final_chunk(
        self,
        chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        if len(chunks) < 2:
            return chunks

        final_chunk = chunks[-1]

        if final_chunk.length >= self.config.min_chunk_chars:
            return chunks

        previous_chunk = chunks[-2]

        merged_text = (
            previous_chunk.text.rstrip()
            + "\n\n"
            + final_chunk.text.lstrip()
        ).strip()

        merged_metadata = dict(previous_chunk.metadata)

        merged_chunk = DocumentChunk(
            chunk_id=self._build_chunk_id(
                previous_chunk.source_id,
                previous_chunk.index,
                merged_text,
            ),
            source_id=previous_chunk.source_id,
            index=previous_chunk.index,
            text=merged_text,
            start_char=previous_chunk.start_char,
            end_char=final_chunk.end_char,
            metadata=merged_metadata,
        )

        return [
            *chunks[:-2],
            merged_chunk,
        ]

    def chunk_text(
        self,
        text: str,
        *,
        source_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[DocumentChunk]:
        """
        Divide um texto e retorna uma lista de DocumentChunk.
        """

        source_id = source_id.strip()

        if not source_id:
            raise ChunkingError(
                "source_id não pode estar vazio."
            )

        normalized_text = self.normalize_text(text)

        if not normalized_text:
            return []

        base_metadata = dict(metadata or {})
        chunks: list[DocumentChunk] = []

        start = 0
        index = 0
        text_length = len(normalized_text)

        while start < text_length:
            end = self._find_natural_end(
                normalized_text,
                start,
            )

            end = self._trim_end_whitespace(
                normalized_text,
                end,
                start,
            )

            if end <= start:
                end = min(
                    start + self.config.chunk_size_chars,
                    text_length,
                )

            chunk_text = normalized_text[
                start:end
            ].strip()

            if chunk_text:
                chunk_metadata = dict(base_metadata)
                chunk_metadata["chunk_index"] = index

                chunks.append(
                    DocumentChunk(
                        chunk_id=self._build_chunk_id(
                            source_id,
                            index,
                            chunk_text,
                        ),
                        source_id=source_id,
                        index=index,
                        text=chunk_text,
                        start_char=start,
                        end_char=end,
                        metadata=chunk_metadata,
                    )
                )

                index += 1

            if end >= text_length:
                break

            next_start = max(
                end - self.config.overlap_chars,
                start + 1,
            )

            next_start = self._skip_leading_whitespace(
                normalized_text,
                next_start,
            )

            if next_start <= start:
                next_start = end

            start = next_start

        return self._merge_small_final_chunk(
            chunks
        )
