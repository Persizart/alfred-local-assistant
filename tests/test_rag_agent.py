from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from agents.rag_agent import (
    RAGAgent,
    RAGAgentError,
)
from rag.retriever import (
    RetrievalResult,
    RetrievedChunk,
)
from rag.service import RAGPromptContext


class FakeChatProvider:
    """
    Simula o Qwen.

    Permite definir uma resposta para a geração inicial
    e outra para a revisão de fidelidade.
    """

    def __init__(
        self,
        responses: list[str] | None = None,
    ) -> None:
        self.responses = responses or [
            "O Alfred é um assistente local.",
            "O Alfred é um assistente local.",
        ]

        self.received_messages: list[
            list[dict[str, str]]
        ] = []

    def chat(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        self.received_messages.append(
            messages
        )

        response_index = min(
            len(self.received_messages) - 1,
            len(self.responses) - 1,
        )

        return self.responses[
            response_index
        ]


@dataclass
class FakeReport:
    text: str

    def format_report(self) -> str:
        return self.text


class FakeRAGService:
    INSUFFICIENT_INFORMATION_MESSAGE = (
        "Os documentos indexados não contêm informação "
        "suficiente para responder a essa pergunta."
    )

    def __init__(self) -> None:
        self.closed = False
        self.removed_count = 2
        self.cleared_count = 4
        self.has_retrieval_results = True

        self.indexed_file: str | None = None
        self.indexed_directory: str | None = None
        self.removed_source: str | None = None
        self.reviewed_draft: str | None = None

    def close(self) -> None:
        self.closed = True

    def check_status(self) -> FakeReport:
        return FakeReport(
            "Status do RAG funcionando."
        )

    def index_file(
        self,
        file_path: str | Path,
    ) -> FakeReport:
        self.indexed_file = str(
            file_path
        )

        return FakeReport(
            "Arquivo indexado com sucesso."
        )

    def index_directory(
        self,
        directory_path: str | Path,
    ) -> FakeReport:
        self.indexed_directory = str(
            directory_path
        )

        return FakeReport(
            "Pasta indexada com sucesso."
        )

    def _retrieval(
        self,
        query: str,
    ) -> RetrievalResult:
        if not self.has_retrieval_results:
            return RetrievalResult(
                query=query,
                chunks=[],
                context="",
                total_characters=0,
                truncated=False,
            )

        chunk = RetrievedChunk(
            chunk_id="chunk-1",
            source_id=(
                "C:\\Documentos\\README.md"
            ),
            index=0,
            text=(
                "Alfred é um assistente pessoal local "
                "desenvolvido em Python."
            ),
            score=0.90,
            start_char=0,
            end_char=60,
            metadata={
                "file_name": "README.md",
            },
        )

        context = (
            "[DOCUMENTO 1]\n"
            "Fonte: C:\\Documentos\\README.md\n"
            "Conteúdo:\n"
            f"{chunk.text}\n"
            "[/DOCUMENTO 1]"
        )

        return RetrievalResult(
            query=query,
            chunks=[chunk],
            context=context,
            total_characters=len(
                context
            ),
            truncated=False,
        )

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: object = None,
    ) -> RetrievalResult:
        del top_k
        del minimum_score
        del source_ids

        return self._retrieval(
            query
        )

    def prepare_prompt_context(
        self,
        question: str,
        *,
        top_k: int | None = None,
        minimum_score: float | None = None,
        source_ids: object = None,
    ) -> RAGPromptContext:
        del top_k
        del minimum_score
        del source_ids

        retrieval = self._retrieval(
            question
        )

        return RAGPromptContext(
            question=question,
            retrieval=retrieval,
            system_instruction=(
                "Use somente as evidências documentais."
            ),
            user_prompt=(
                "Pergunta:\n"
                f"{question}\n\n"
                "Evidências:\n"
                f"{retrieval.context}"
            ),
        )

    def prepare_grounding_review(
        self,
        prompt_context: RAGPromptContext,
        draft_answer: str,
    ) -> list[dict[str, str]]:
        self.reviewed_draft = (
            draft_answer
        )

        return [
            {
                "role": "system",
                "content": (
                    "Remova afirmações sem sustentação."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Pergunta:\n"
                    f"{prompt_context.question}\n\n"
                    "Resposta preliminar:\n"
                    f"{draft_answer}"
                ),
            },
        ]

    @staticmethod
    def format_sources() -> str:
        return (
            "Documentos indexados: 1\n\n"
            "1. C:\\Documentos\\README.md"
        )

    def remove_source(
        self,
        file_path: str | Path,
    ) -> int:
        self.removed_source = str(
            file_path
        )

        return self.removed_count

    def clear_index(self) -> int:
        return self.cleared_count


@pytest.fixture
def fake_service() -> FakeRAGService:
    return FakeRAGService()


@pytest.fixture
def agent(
    fake_service: FakeRAGService,
) -> RAGAgent:
    return RAGAgent(
        service=fake_service,
    )


def test_agent_status(
    agent: RAGAgent,
) -> None:
    result = agent.status()

    assert result == (
        "Status do RAG funcionando."
    )


def test_agent_indexes_file(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    result = agent.index_file(
        "README.md"
    )

    assert result == (
        "Arquivo indexado com sucesso."
    )

    assert fake_service.indexed_file == (
        "README.md"
    )


def test_agent_indexes_directory(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    result = agent.index_directory(
        "documentos"
    )

    assert result == (
        "Pasta indexada com sucesso."
    )

    assert (
        fake_service.indexed_directory
        == "documentos"
    )


def test_agent_searches_documents(
    agent: RAGAgent,
) -> None:
    result = agent.search(
        "O que é o Alfred?"
    )

    assert (
        "README.md"
        in result
    )

    assert (
        "assistente pessoal"
        in result
    )


def test_agent_uses_two_model_calls(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    chat_provider = FakeChatProvider(
        responses=[
            (
                "O Alfred é um assistente local.\n\n"
                "Fonte: [README.md]"
                "(C:\\Documentos\\README.md)"
            ),
            (
                "O Alfred é um assistente pessoal local "
                "desenvolvido em Python."
            ),
        ]
    )

    result = agent.answer_question(
        "O que é o Alfred?",
        chat_provider=chat_provider,
    )

    assert len(
        chat_provider.received_messages
    ) == 2

    assert fake_service.reviewed_draft == (
        "O Alfred é um assistente local."
    )

    assert result.answer == (
        "O Alfred é um assistente pessoal local "
        "desenvolvido em Python."
    )


def test_agent_adds_sources_only_once(
    agent: RAGAgent,
) -> None:
    chat_provider = FakeChatProvider(
        responses=[
            (
                "O Alfred é um assistente local.\n\n"
                "Fontes consultadas:\n"
                "- C:\\Documentos\\README.md"
            ),
            (
                "O Alfred é um assistente pessoal local.\n\n"
                "Fontes consultadas:\n"
                "- C:\\Documentos\\README.md"
            ),
        ]
    )

    result = agent.answer_question(
        "O que é o Alfred?",
        chat_provider=chat_provider,
    )

    report = result.format_report()

    assert report.count(
        "Fontes consultadas:"
    ) == 1

    assert report.count(
        "C:\\Documentos\\README.md"
    ) == 1


def test_agent_removes_markdown_file_link(
    agent: RAGAgent,
) -> None:
    chat_provider = FakeChatProvider(
        responses=[
            (
                "Leia o [README.md]"
                "(C:\\Documentos\\README.md)."
            ),
            (
                "O documento se chama [README.md]"
                "(C:\\Documentos\\README.md)."
            ),
        ]
    )

    result = agent.answer_question(
        "Qual documento foi consultado?",
        chat_provider=chat_provider,
    )

    assert (
        "[README.md]("
        not in result.answer
    )

    assert (
        "README.md"
        in result.answer
    )


def test_agent_skips_model_without_documents(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    fake_service.has_retrieval_results = False

    chat_provider = FakeChatProvider()

    result = agent.answer_question(
        "Qual informação existe?",
        chat_provider=chat_provider,
    )

    assert not result.found_documents

    assert result.answer == (
        fake_service
        .INSUFFICIENT_INFORMATION_MESSAGE
    )

    assert (
        chat_provider.received_messages
        == []
    )


def test_agent_removes_source(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    result = agent.remove_source(
        "README.md"
    )

    assert (
        "Trechos removidos: 2"
        in result
    )

    assert fake_service.removed_source == (
        "README.md"
    )


def test_agent_reports_missing_source(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    fake_service.removed_count = 0

    result = agent.remove_source(
        "inexistente.txt"
    )

    assert result == (
        "O documento não estava presente "
        "no índice."
    )


def test_agent_clears_index(
    agent: RAGAgent,
) -> None:
    result = agent.clear_index()

    assert (
        "Trechos removidos: 4"
        in result
    )


def test_agent_close(
    agent: RAGAgent,
    fake_service: FakeRAGService,
) -> None:
    agent.close()

    assert fake_service.closed

    with pytest.raises(
        RAGAgentError
    ):
        agent.status()