from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from rag.retriever import RetrievalResult
from rag.service import (
    RAGPromptContext,
    RAGService,
    RAGServiceConfig,
    RAGServiceError,
)


class RAGAgentError(RuntimeError):
    """Erro ocorrido durante uma operação do agente RAG."""


class ChatProvider(Protocol):
    """Contrato mínimo para comunicação com o modelo."""

    def chat(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        ...


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    """
    Resposta produzida usando documentos locais.

    As fontes são adicionadas somente por este objeto,
    depois que a resposta do modelo já foi revisada.
    """

    question: str
    answer: str
    retrieval: RetrievalResult

    @property
    def found_documents(self) -> bool:
        return self.retrieval.found

    @property
    def source_count(self) -> int:
        return len(
            {
                chunk.source_id.casefold()
                for chunk in self.retrieval.chunks
            }
        )

    @property
    def sources(self) -> list[str]:
        sources: list[str] = []
        seen_sources: set[str] = set()

        for chunk in self.retrieval.chunks:
            source = chunk.source_id.strip()

            if not source:
                continue

            comparison_value = source.casefold()

            if comparison_value in seen_sources:
                continue

            seen_sources.add(
                comparison_value
            )

            sources.append(
                source
            )

        return sources

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "found_documents": self.found_documents,
            "source_count": self.source_count,
            "sources": self.sources,
            "retrieval": self.retrieval.to_dict(),
        }

    def format_report(self) -> str:
        answer = self.answer.strip()

        if not self.found_documents:
            return answer

        sources = self.sources

        if not sources:
            return answer

        lines = [
            answer,
            "",
            "Fontes consultadas:",
        ]

        for source in sources:
            lines.append(
                f"- {source}"
            )

        return "\n".join(lines)


class RAGAgent:
    """
    Agente responsável pelos documentos locais do Alfred.

    O fluxo de resposta documental possui duas chamadas ao modelo:

    1. geração da resposta preliminar;
    2. revisão de fidelidade baseada nos mesmos trechos.

    As fontes são adicionadas pelo código, não pelo modelo.
    """

    _source_heading_pattern = re.compile(
        r"(?im)^\s*(?:fontes?|referências?|referencias?)"
        r"(?:\s+consultadas?)?\s*:\s*$"
    )

    _source_line_pattern = re.compile(
        r"(?im)^\s*(?:fonte|source)\s*:\s*.*$"
    )

    _markdown_file_link_pattern = re.compile(
        r"\[([^\]]+)\]\("
        r"(?:[A-Za-z]:\\|file:|/)[^)]+"
        r"\)"
    )

    def __init__(
        self,
        *,
        service: RAGService | None = None,
        config: RAGServiceConfig | None = None,
    ) -> None:
        if (
            service is not None
            and config is not None
        ):
            raise RAGAgentError(
                "Informe service ou config, não os dois."
            )

        try:
            self.service = (
                service
                if service is not None
                else RAGService(config)
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise RAGAgentError(
                "Não foi possível iniciar o agente RAG. "
                f"Motivo: {error}"
            ) from error

        self._closed = False

    def __enter__(self) -> RAGAgent:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exception_type: object,
        exception: object,
        traceback: object,
    ) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RAGAgentError(
                "O agente RAG já foi encerrado."
            )

    @staticmethod
    def _wrap_error(
        operation: str,
        error: Exception,
    ) -> RAGAgentError:
        return RAGAgentError(
            f"Não foi possível {operation}. "
            f"Motivo: {error}"
        )

    @staticmethod
    def _normalize_question(
        question: str,
    ) -> str:
        if not isinstance(
            question,
            str,
        ):
            raise RAGAgentError(
                "A pergunta deve ser uma string."
            )

        normalized = question.replace(
            "\x00",
            "",
        ).strip()

        if not normalized:
            raise RAGAgentError(
                "A pergunta não pode estar vazia."
            )

        if len(normalized) > 10_000:
            raise RAGAgentError(
                "A pergunta ultrapassa o limite "
                "de 10.000 caracteres."
            )

        return normalized

    @classmethod
    def _remove_model_source_section(
        cls,
        answer: str,
    ) -> str:
        """
        Remove fontes que o modelo tenha inserido por conta própria.

        As fontes oficiais serão adicionadas depois por RAGAnswer.
        """

        cleaned = answer.replace(
            "\x00",
            "",
        ).strip()

        cleaned = cls._markdown_file_link_pattern.sub(
            r"\1",
            cleaned,
        )

        heading_match = cls._source_heading_pattern.search(
            cleaned
        )

        if heading_match is not None:
            cleaned = cleaned[
                :heading_match.start()
            ].rstrip()

        cleaned = cls._source_line_pattern.sub(
            "",
            cleaned,
        )

        cleaned = re.sub(
            r"\n{3,}",
            "\n\n",
            cleaned,
        )

        return cleaned.strip()

    @classmethod
    def _normalize_model_answer(
        cls,
        answer: object,
    ) -> str:
        normalized = cls._remove_model_source_section(
            str(answer)
        )

        if not normalized:
            raise RAGAgentError(
                "O modelo retornou uma resposta vazia."
            )

        if len(normalized) > 30_000:
            raise RAGAgentError(
                "O modelo retornou uma resposta "
                "maior que o limite permitido."
            )

        return normalized

    def close(self) -> None:
        if self._closed:
            return

        self.service.close()
        self._closed = True

    def status(self) -> str:
        self._ensure_open()

        try:
            result = self.service.check_status()

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "consultar o status do RAG",
                error,
            ) from error

        return result.format_report()

    def index_file(
        self,
        file_path: str | Path,
    ) -> str:
        self._ensure_open()

        try:
            result = self.service.index_file(
                file_path
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "indexar o arquivo",
                error,
            ) from error

        return result.format_report()

    def index_directory(
        self,
        directory_path: str | Path,
    ) -> str:
        self._ensure_open()

        try:
            result = self.service.index_directory(
                directory_path
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "indexar a pasta",
                error,
            ) from error

        return result.format_report()

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> str:
        self._ensure_open()

        try:
            result = self.service.search(
                query,
                top_k=top_k,
                minimum_score=minimum_score,
                source_ids=source_ids,
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "pesquisar nos documentos",
                error,
            ) from error

        return result.format_report()

    def prepare_question(
        self,
        question: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> RAGPromptContext:
        self._ensure_open()

        normalized_question = (
            self._normalize_question(
                question
            )
        )

        try:
            return self.service.prepare_prompt_context(
                normalized_question,
                top_k=top_k,
                minimum_score=minimum_score,
                source_ids=source_ids,
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "preparar a consulta aos documentos",
                error,
            ) from error

    def answer_question(
        self,
        question: str,
        *,
        chat_provider: ChatProvider,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> RAGAnswer:
        """
        Pesquisa os documentos, gera uma resposta preliminar
        e executa uma segunda revisão de fidelidade.
        """

        self._ensure_open()

        prompt_context = self.prepare_question(
            question,
            top_k=top_k,
            minimum_score=minimum_score,
            source_ids=source_ids,
        )

        if not prompt_context.found:
            return RAGAnswer(
                question=prompt_context.question,
                answer=(
                    self.service
                    .INSUFFICIENT_INFORMATION_MESSAGE
                ),
                retrieval=prompt_context.retrieval,
            )

        generation_messages = [
            {
                "role": "system",
                "content": (
                    prompt_context.system_instruction
                ),
            },
            {
                "role": "user",
                "content": (
                    prompt_context.user_prompt
                ),
            },
        ]

        try:
            draft_answer = chat_provider.chat(
                generation_messages
            )

        except Exception as error:
            raise self._wrap_error(
                "obter a resposta preliminar do modelo",
                error,
            ) from error

        normalized_draft = (
            self._normalize_model_answer(
                draft_answer
            )
        )

        try:
            review_messages = (
                self.service
                .prepare_grounding_review(
                    prompt_context,
                    normalized_draft,
                )
            )

            reviewed_answer = chat_provider.chat(
                review_messages
            )

        except Exception as error:
            raise self._wrap_error(
                "revisar a fidelidade da resposta",
                error,
            ) from error

        final_answer = (
            self._normalize_model_answer(
                reviewed_answer
            )
        )

        return RAGAnswer(
            question=prompt_context.question,
            answer=final_answer,
            retrieval=prompt_context.retrieval,
        )

    def list_sources(self) -> str:
        self._ensure_open()

        try:
            return self.service.format_sources()

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "listar os documentos indexados",
                error,
            ) from error

    def remove_source(
        self,
        file_path: str | Path,
    ) -> str:
        self._ensure_open()

        try:
            removed_count = (
                self.service.remove_source(
                    file_path
                )
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "remover o documento do índice",
                error,
            ) from error

        if removed_count == 0:
            return (
                "O documento não estava presente no índice."
            )

        return (
            "Documento removido do índice.\n"
            f"Trechos removidos: {removed_count}"
        )

    def clear_index(self) -> str:
        self._ensure_open()

        try:
            removed_count = (
                self.service.clear_index()
            )

        except (
            RAGServiceError,
            OSError,
            ValueError,
        ) as error:
            raise self._wrap_error(
                "limpar o índice vetorial",
                error,
            ) from error

        return (
            "Índice vetorial limpo.\n"
            f"Trechos removidos: {removed_count}"
        )