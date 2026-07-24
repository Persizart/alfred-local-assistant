from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from agents.programming_agent import (
    ProgrammingAgent,
    ProgrammingAgentError,
    ProgrammingAgentValidationError,
)


class FakeChatProvider:
    def __init__(
        self,
        responses: list[str],
    ) -> None:
        self.responses = list(responses)
        self.messages: list[list[dict[str, str]]] = []

    def chat(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        self.messages.append(messages)

        if not self.responses:
            raise AssertionError(
                "Não existe resposta simulada disponível."
            )

        return self.responses.pop(0)


def json_response(
    payload: dict[str, object],
) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
    )


@pytest.fixture
def allowed_directory(
    tmp_path: Path,
) -> Path:
    directory = tmp_path / "permitido"
    directory.mkdir()
    return directory


def create_agent(
    allowed_directory: Path,
    *responses: str,
    max_source_chars: int = 120_000,
    max_generated_chars: int = 200_000,
) -> tuple[ProgrammingAgent, FakeChatProvider]:
    provider = FakeChatProvider(
        list(responses)
    )

    agent = ProgrammingAgent(
        provider,
        allowed_roots=[
            allowed_directory,
        ],
        max_source_chars=max_source_chars,
        max_generated_chars=max_generated_chars,
    )

    return agent, provider


def test_analyze_python_file(
    allowed_directory: Path,
) -> None:
    source = (
        "def somar(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )

    file_path = (
        allowed_directory
        / "calculadora.py"
    )

    file_path.write_text(
        source,
        encoding="utf-8",
    )

    agent, provider = create_agent(
        allowed_directory,
        json_response(
            {
                "summary": "Função simples de soma.",
                "issues": [],
                "suggestions": [
                    "Adicionar testes unitários.",
                ],
                "recommended_tests": [
                    "Testar números positivos e negativos.",
                ],
            }
        ),
    )

    result = agent.analyze_file(
        str(file_path),
        instruction="Revise a função.",
    )

    assert result.file_path == str(
        file_path.resolve()
    )

    assert result.language == "Python"

    assert result.source_hash == (
        hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()
    )

    assert result.summary == (
        "Função simples de soma."
    )

    assert result.issues == ()

    assert result.suggestions == (
        "Adicionar testes unitários.",
    )

    assert result.recommended_tests == (
        "Testar números positivos e negativos.",
    )

    sent_prompt = (
        provider.messages[0][1]["content"]
    )

    assert "Revise a função." in sent_prompt
    assert source in sent_prompt


def test_analyze_accepts_fenced_json(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "dados.json"
    )

    file_path.write_text(
        '{"ativo": true}',
        encoding="utf-8",
    )

    response = (
        "```json\n"
        '{"summary":"JSON válido","issues":[],'
        '"suggestions":[],"recommended_tests":[]}'
        "\n```"
    )

    agent, _ = create_agent(
        allowed_directory,
        response,
    )

    result = agent.analyze_file(
        str(file_path)
    )

    assert result.language == "JSON"
    assert result.summary == "JSON válido"


def test_rejects_file_outside_allowed_root(
    tmp_path: Path,
    allowed_directory: Path,
) -> None:
    outside_file = (
        tmp_path
        / "fora.py"
    )

    outside_file.write_text(
        "print('fora')\n",
        encoding="utf-8",
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "summary": "Não deve ser usado.",
                "issues": [],
                "suggestions": [],
                "recommended_tests": [],
            }
        ),
    )

    with pytest.raises(
        ProgrammingAgentError,
        match="Desktop, Documents ou Downloads",
    ):
        agent.analyze_file(
            str(outside_file)
        )


def test_rejects_unsupported_extension(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "arquivo.bin"
    )

    file_path.write_bytes(
        b"\x00\x01"
    )

    agent, _ = create_agent(
        allowed_directory,
    )

    with pytest.raises(
        ProgrammingAgentError,
        match="Extensão não suportada",
    ):
        agent.analyze_file(
            str(file_path)
        )


def test_rejects_source_over_limit(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "grande.py"
    )

    file_path.write_text(
        "print('muito grande')\n",
        encoding="utf-8",
    )

    agent, _ = create_agent(
        allowed_directory,
        max_source_chars=5,
    )

    with pytest.raises(
        ProgrammingAgentError,
        match="ultrapassa o limite",
    ):
        agent.analyze_file(
            str(file_path)
        )


def test_generate_python_file_without_writing(
    allowed_directory: Path,
) -> None:
    target_path = (
        allowed_directory
        / "novo.py"
    )

    generated_content = (
        "def saudacao(nome: str) -> str:\n"
        "    return f'Olá, {nome}!'\n"
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "content": generated_content,
                "explanation": (
                    "Criada uma função de saudação."
                ),
                "warnings": [],
            }
        ),
    )

    result = agent.generate_file(
        str(target_path),
        "Crie uma função de saudação.",
        project_context="Projeto Python 3.12.",
    )

    assert result.operation == "create_file"
    assert result.target_path == str(
        target_path.resolve()
    )

    assert result.language == "Python"
    assert result.content == (
        generated_content.strip()
    )

    assert result.original_source_hash is None
    assert not target_path.exists()


def test_generate_marks_existing_file_as_replacement(
    allowed_directory: Path,
) -> None:
    target_path = (
        allowed_directory
        / "existente.py"
    )

    original_content = (
        "valor = 1\n"
    )

    target_path.write_text(
        original_content,
        encoding="utf-8",
    )

    proposed_content = (
        "valor = 2\n"
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "content": proposed_content,
                "explanation": "Valor atualizado.",
                "warnings": [
                    "Revisar antes de aplicar.",
                ],
            }
        ),
    )

    result = agent.generate_file(
        str(target_path),
        "Atualize o valor.",
    )

    assert result.operation == "replace_file"

    assert result.original_source_hash == (
        hashlib.sha256(
            original_content.encode("utf-8")
        ).hexdigest()
    )

    assert result.warnings == (
        "Revisar antes de aplicar.",
    )

    assert target_path.read_text(
        encoding="utf-8"
    ) == original_content


def test_rejects_invalid_generated_python(
    allowed_directory: Path,
) -> None:
    target_path = (
        allowed_directory
        / "invalido.py"
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "content": "def quebrado(:\n    pass",
                "explanation": "Código inválido.",
                "warnings": [],
            }
        ),
    )

    with pytest.raises(
        ProgrammingAgentValidationError,
        match="erro de sintaxe",
    ):
        agent.generate_file(
            str(target_path),
            "Gere um arquivo.",
        )


def test_rejects_invalid_generated_json(
    allowed_directory: Path,
) -> None:
    target_path = (
        allowed_directory
        / "invalido.json"
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "content": '{"nome": }',
                "explanation": "JSON inválido.",
                "warnings": [],
            }
        ),
    )

    with pytest.raises(
        ProgrammingAgentValidationError,
        match="JSON gerado é inválido",
    ):
        agent.generate_file(
            str(target_path),
            "Gere um JSON.",
        )


def test_rejects_generated_content_over_limit(
    allowed_directory: Path,
) -> None:
    target_path = (
        allowed_directory
        / "grande.txt"
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "content": "conteúdo longo",
                "explanation": "Texto.",
                "warnings": [],
            }
        ),
        max_generated_chars=5,
    )

    with pytest.raises(
        ProgrammingAgentValidationError,
        match="ultrapassa o limite",
    ):
        agent.generate_file(
            str(target_path),
            "Gere um texto.",
        )


def test_revise_file_returns_complete_proposal(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "modulo.py"
    )

    original_content = (
        "def dobro(valor):\n"
        "    return valor * 2\n"
    )

    revised_content = (
        "def dobro(valor: int) -> int:\n"
        "    return valor * 2\n"
    )

    file_path.write_text(
        original_content,
        encoding="utf-8",
    )

    agent, provider = create_agent(
        allowed_directory,
        json_response(
            {
                "content": revised_content,
                "explanation": (
                    "Adicionadas anotações de tipo."
                ),
                "warnings": [],
            }
        ),
    )

    result = agent.revise_file(
        str(file_path),
        "Adicione tipos sem alterar o comportamento.",
    )

    assert result.operation == "replace_file"
    assert result.content == (
        revised_content.strip()
    )

    assert result.original_source_hash == (
        hashlib.sha256(
            original_content.encode("utf-8")
        ).hexdigest()
    )

    assert file_path.read_text(
        encoding="utf-8"
    ) == original_content

    sent_prompt = (
        provider.messages[0][1]["content"]
    )

    assert (
        "Adicione tipos sem alterar o comportamento."
        in sent_prompt
    )

    assert original_content in sent_prompt


def test_rejects_invalid_model_json(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "arquivo.py"
    )

    file_path.write_text(
        "print('ok')\n",
        encoding="utf-8",
    )

    agent, _ = create_agent(
        allowed_directory,
        "resposta sem JSON",
    )

    with pytest.raises(
        ProgrammingAgentError,
        match="objeto JSON válido",
    ):
        agent.analyze_file(
            str(file_path)
        )


def test_analysis_requires_summary(
    allowed_directory: Path,
) -> None:
    file_path = (
        allowed_directory
        / "arquivo.py"
    )

    file_path.write_text(
        "print('ok')\n",
        encoding="utf-8",
    )

    agent, _ = create_agent(
        allowed_directory,
        json_response(
            {
                "summary": "",
                "issues": [],
                "suggestions": [],
                "recommended_tests": [],
            }
        ),
    )

    with pytest.raises(
        ProgrammingAgentError,
        match="resumo da análise",
    ):
        agent.analyze_file(
            str(file_path)
        )