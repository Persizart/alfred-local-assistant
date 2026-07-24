from __future__ import annotations

import ast
import hashlib
import json
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from llm.ollama_client import ChatMessage


class ProgrammingAgentError(RuntimeError):
    """Erro ao analisar ou gerar código com o agente de programação."""


class ProgrammingAgentValidationError(ProgrammingAgentError):
    """Conteúdo gerado que não passou pelas validações locais."""


class ChatProvider(Protocol):
    def chat(
        self,
        messages: list[ChatMessage],
    ) -> str:
        """Retorna a resposta textual produzida pelo modelo."""


@dataclass(frozen=True, slots=True)
class ProgrammingAnalysis:
    file_path: str
    language: str
    source_hash: str
    summary: str
    issues: tuple[str, ...]
    suggestions: tuple[str, ...]
    recommended_tests: tuple[str, ...]

    def format_report(self) -> str:
        issues_text = (
            "\n".join(
                f"- {item}"
                for item in self.issues
            )
            if self.issues
            else "- Nenhum problema relevante identificado."
        )

        suggestions_text = (
            "\n".join(
                f"- {item}"
                for item in self.suggestions
            )
            if self.suggestions
            else "- Nenhuma alteração obrigatória sugerida."
        )

        tests_text = (
            "\n".join(
                f"- {item}"
                for item in self.recommended_tests
            )
            if self.recommended_tests
            else "- Nenhum teste adicional sugerido."
        )

        return (
            f"Arquivo: {self.file_path}\n"
            f"Linguagem: {self.language}\n"
            f"SHA-256 analisado: {self.source_hash}\n\n"
            f"Resumo:\n{self.summary}\n\n"
            f"Problemas encontrados:\n{issues_text}\n\n"
            f"Sugestões:\n{suggestions_text}\n\n"
            f"Testes recomendados:\n{tests_text}"
        )


@dataclass(frozen=True, slots=True)
class ProgrammingArtifact:
    operation: str
    target_path: str
    language: str
    content: str
    content_hash: str
    explanation: str
    warnings: tuple[str, ...]
    original_source_hash: str | None = None

    def format_report(
        self,
        *,
        include_content: bool = True,
    ) -> str:
        warnings_text = (
            "\n".join(
                f"- {item}"
                for item in self.warnings
            )
            if self.warnings
            else "- Nenhum alerta informado."
        )

        original_hash_text = (
            self.original_source_hash
            if self.original_source_hash is not None
            else "(arquivo novo)"
        )

        report = (
            f"Operação proposta: {self.operation}\n"
            f"Destino: {self.target_path}\n"
            f"Linguagem: {self.language}\n"
            f"SHA-256 original: {original_hash_text}\n"
            f"SHA-256 proposto: {self.content_hash}\n\n"
            f"Explicação:\n{self.explanation}\n\n"
            f"Alertas:\n{warnings_text}"
        )

        if include_content:
            report += (
                "\n\nConteúdo proposto:\n"
                f"{self.content}"
            )

        return report


ANALYSIS_SYSTEM_PROMPT = """
Você é o Agente de Programação do Alfred.

Analise somente o código fornecido. Não invente arquivos, dependências,
resultados de execução ou informações ausentes.

Responda somente com um objeto JSON válido, sem Markdown e sem texto fora
do JSON.

Formato obrigatório:

{
  "summary": "resumo técnico objetivo",
  "issues": ["problema encontrado"],
  "suggestions": ["correção ou melhoria sugerida"],
  "recommended_tests": ["teste recomendado"]
}

Regras:
- Responda em português brasileiro.
- Diferencie erro confirmado de possibilidade.
- Não afirme que o código foi executado.
- Priorize correção, segurança, legibilidade e manutenção.
- Não proponha comandos destrutivos.
- Não sugira desativar antivírus, firewall ou controles de segurança.
- Quando não houver problema, use listas vazias.
""".strip()


GENERATION_SYSTEM_PROMPT = """
Você é o Agente de Programação do Alfred.

Gere o conteúdo completo de um único arquivo conforme os requisitos.
Responda somente com um objeto JSON válido, sem Markdown e sem texto fora
do JSON.

Formato obrigatório:

{
  "content": "conteúdo completo do arquivo",
  "explanation": "explicação objetiva",
  "warnings": ["alerta relevante"]
}

Regras:
- O campo content deve conter somente o conteúdo final do arquivo.
- Não use blocos Markdown dentro de content.
- Não omita partes com comentários como 'restante do código'.
- Não invente resultados de testes ou de execução.
- Não inclua credenciais, segredos ou dados pessoais.
- Não gere código destrutivo, malware, persistência oculta ou evasão.
- Preserve os controles de segurança descritos no pedido.
- Responda em português brasileiro nos campos explicativos.
""".strip()


REVISION_SYSTEM_PROMPT = """
Você é o Agente de Programação do Alfred.

Revise o arquivo fornecido conforme a solicitação. Retorne o conteúdo
completo do arquivo revisado.
Responda somente com um objeto JSON válido, sem Markdown e sem texto fora
do JSON.

Formato obrigatório:

{
  "content": "conteúdo completo revisado",
  "explanation": "alterações realizadas",
  "warnings": ["alerta relevante"]
}

Regras:
- Preserve funcionalidades não relacionadas à solicitação.
- Não remova controles de segurança sem pedido explícito e justificável.
- Não use comentários como 'código existente' ou 'restante permanece igual'.
- Não invente resultados de testes ou de execução.
- Não gere código destrutivo, malware, persistência oculta ou evasão.
- O campo content deve conter o arquivo inteiro, sem blocos Markdown.
- Responda em português brasileiro nos campos explicativos.
""".strip()


class ProgrammingAgent:
    SUPPORTED_LANGUAGES = {
        ".py": "Python",
        ".pyi": "Python",
        ".js": "JavaScript",
        ".jsx": "JavaScript React",
        ".mjs": "JavaScript",
        ".cjs": "JavaScript",
        ".ts": "TypeScript",
        ".tsx": "TypeScript React",
        ".html": "HTML",
        ".htm": "HTML",
        ".css": "CSS",
        ".scss": "SCSS",
        ".json": "JSON",
        ".yaml": "YAML",
        ".yml": "YAML",
        ".toml": "TOML",
        ".sql": "SQL",
        ".java": "Java",
        ".c": "C",
        ".h": "C/C++ Header",
        ".cpp": "C++",
        ".cc": "C++",
        ".cxx": "C++",
        ".hpp": "C++ Header",
        ".cs": "C#",
        ".go": "Go",
        ".rs": "Rust",
        ".php": "PHP",
        ".rb": "Ruby",
        ".sh": "Shell",
        ".ps1": "PowerShell",
        ".md": "Markdown",
        ".txt": "Texto",
    }

    def __init__(
        self,
        chat_provider: ChatProvider,
        *,
        max_source_chars: int = 120_000,
        max_generated_chars: int = 200_000,
        allowed_roots: list[Path] | None = None,
    ) -> None:
        self.chat_provider = chat_provider
        self.max_source_chars = max_source_chars
        self.max_generated_chars = max_generated_chars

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

    @staticmethod
    def _source_hash(source: str) -> str:
        return hashlib.sha256(
            source.encode(
                "utf-8",
                errors="replace",
            )
        ).hexdigest()

    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""

        return str(value).strip()

    @classmethod
    def _string_list(
        cls,
        value: Any,
    ) -> tuple[str, ...]:
        if value is None:
            return ()

        if isinstance(value, str):
            text = value.strip()
            return (text,) if text else ()

        if not isinstance(value, list):
            raise ProgrammingAgentError(
                "O modelo retornou uma lista em formato inválido."
            )

        result: list[str] = []

        for item in value:
            text = cls._clean_text(item)

            if text and text not in result:
                result.append(text)

        return tuple(result)

    def _is_allowed_path(
        self,
        path: Path,
    ) -> bool:
        resolved_path = path.resolve()

        for root in self.allowed_roots:
            try:
                resolved_root = root.expanduser().resolve()

            except OSError:
                continue

            if (
                resolved_path == resolved_root
                or resolved_root in resolved_path.parents
            ):
                return True

        return False

    def _resolve_existing_file(
        self,
        file_path: str,
    ) -> Path:
        path = Path(
            file_path
        ).expanduser().resolve()

        if not path.exists():
            raise ProgrammingAgentError(
                f"O arquivo não existe: {path}"
            )

        if not path.is_file():
            raise ProgrammingAgentError(
                "O caminho informado não é um arquivo."
            )

        if not self._is_allowed_path(path):
            raise ProgrammingAgentError(
                "O arquivo deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        self._language_for_path(path)

        return path

    def _resolve_target_file(
        self,
        file_path: str,
    ) -> Path:
        path = Path(
            file_path
        ).expanduser().resolve()

        if not self._is_allowed_path(path):
            raise ProgrammingAgentError(
                "O destino deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        if path.exists() and not path.is_file():
            raise ProgrammingAgentError(
                "O destino informado não é um arquivo."
            )

        self._language_for_path(path)

        return path

    @classmethod
    def _language_for_path(
        cls,
        path: Path,
    ) -> str:
        extension = path.suffix.casefold()
        language = cls.SUPPORTED_LANGUAGES.get(
            extension
        )

        if language is None:
            raise ProgrammingAgentError(
                "Extensão não suportada pelo agente de programação: "
                f"{extension or '(sem extensão)'}"
            )

        return language

    def _read_source(
        self,
        path: Path,
    ) -> str:
        try:
            if path.suffix.casefold() in {
                ".py",
                ".pyi",
            }:
                with tokenize.open(path) as source_file:
                    source = source_file.read()

            else:
                source = path.read_text(
                    encoding="utf-8",
                    errors="replace",
                )

        except (OSError, UnicodeError) as error:
            raise ProgrammingAgentError(
                f"Não foi possível ler o arquivo: {error}"
            ) from error

        if len(source) > self.max_source_chars:
            raise ProgrammingAgentError(
                "O arquivo ultrapassa o limite permitido para análise."
            )

        return source

    @staticmethod
    def _extract_json_object(
        response: str,
    ) -> dict[str, Any]:
        cleaned = response.strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

            cleaned = re.sub(
                r"\s*```$",
                "",
                cleaned,
            )

        try:
            parsed = json.loads(cleaned)

        except json.JSONDecodeError:
            match = re.search(
                r"\{.*\}",
                cleaned,
                flags=re.DOTALL,
            )

            if match is None:
                raise ProgrammingAgentError(
                    "O modelo não retornou um objeto JSON válido."
                )

            try:
                parsed = json.loads(
                    match.group(0)
                )

            except json.JSONDecodeError as error:
                raise ProgrammingAgentError(
                    "O modelo retornou JSON inválido."
                ) from error

        if not isinstance(parsed, dict):
            raise ProgrammingAgentError(
                "A resposta do modelo não é um objeto JSON."
            )

        return parsed

    @staticmethod
    def _remove_code_fence(
        content: str,
    ) -> str:
        cleaned = content.strip()

        fence_match = re.fullmatch(
            r"```[^\n]*\n(.*)\n```",
            cleaned,
            flags=re.DOTALL,
        )

        if fence_match is not None:
            return fence_match.group(1)

        return content

    def _validate_generated_content(
        self,
        content: str,
        *,
        target_path: Path,
    ) -> str:
        content = self._remove_code_fence(
            content
        )

        if not content.strip():
            raise ProgrammingAgentValidationError(
                "O modelo retornou conteúdo vazio."
            )

        if len(content) > self.max_generated_chars:
            raise ProgrammingAgentValidationError(
                "O conteúdo gerado ultrapassa o limite permitido."
            )

        extension = target_path.suffix.casefold()

        if extension in {
            ".py",
            ".pyi",
        }:
            try:
                ast.parse(
                    content,
                    filename=str(target_path),
                    mode="exec",
                )

            except SyntaxError as error:
                line = error.lineno or "?"
                column = error.offset or "?"

                raise ProgrammingAgentValidationError(
                    "O Python gerado possui erro de sintaxe em "
                    f"linha {line}, coluna {column}: {error.msg}"
                ) from error

        elif extension == ".json":
            try:
                json.loads(content)

            except json.JSONDecodeError as error:
                raise ProgrammingAgentValidationError(
                    "O JSON gerado é inválido em "
                    f"linha {error.lineno}, coluna {error.colno}: "
                    f"{error.msg}"
                ) from error

        return content

    def _chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        messages: list[ChatMessage] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

        response = self.chat_provider.chat(
            messages
        )

        return self._extract_json_object(
            response
        )

    def analyze_file(
        self,
        file_path: str,
        *,
        instruction: str | None = None,
    ) -> ProgrammingAnalysis:
        path = self._resolve_existing_file(
            file_path
        )

        language = self._language_for_path(
            path
        )

        source = self._read_source(
            path
        )

        instruction_text = (
            instruction.strip()
            if instruction is not None
            and instruction.strip()
            else "Faça uma análise geral do arquivo."
        )

        response = self._chat_json(
            ANALYSIS_SYSTEM_PROMPT,
            (
                f"Arquivo: {path}\n"
                f"Linguagem: {language}\n"
                f"Solicitação: {instruction_text}\n\n"
                "Conteúdo do arquivo:\n"
                "--- INÍCIO DO ARQUIVO ---\n"
                f"{source}\n"
                "--- FIM DO ARQUIVO ---"
            ),
        )

        summary = self._clean_text(
            response.get("summary")
        )

        if not summary:
            raise ProgrammingAgentError(
                "O modelo não retornou o resumo da análise."
            )

        return ProgrammingAnalysis(
            file_path=str(path),
            language=language,
            source_hash=self._source_hash(source),
            summary=summary,
            issues=self._string_list(
                response.get("issues")
            ),
            suggestions=self._string_list(
                response.get("suggestions")
            ),
            recommended_tests=self._string_list(
                response.get("recommended_tests")
            ),
        )

    def generate_file(
        self,
        file_path: str,
        requirements: str,
        *,
        project_context: str | None = None,
    ) -> ProgrammingArtifact:
        requirements = requirements.strip()

        if not requirements:
            raise ProgrammingAgentError(
                "Os requisitos do arquivo não podem estar vazios."
            )

        path = self._resolve_target_file(
            file_path
        )

        language = self._language_for_path(
            path
        )

        context_text = (
            project_context.strip()
            if project_context is not None
            and project_context.strip()
            else "(nenhum contexto adicional fornecido)"
        )

        response = self._chat_json(
            GENERATION_SYSTEM_PROMPT,
            (
                f"Destino: {path}\n"
                f"Linguagem: {language}\n\n"
                f"Requisitos:\n{requirements}\n\n"
                f"Contexto do projeto:\n{context_text}"
            ),
        )

        content = self._validate_generated_content(
            self._clean_text(
                response.get("content")
            ),
            target_path=path,
        )

        explanation = self._clean_text(
            response.get("explanation")
        )

        if not explanation:
            explanation = (
                "Arquivo completo gerado conforme os requisitos informados."
            )

        original_source_hash: str | None = None

        if path.exists():
            original_source_hash = self._source_hash(
                self._read_source(path)
            )

        return ProgrammingArtifact(
            operation=(
                "replace_file"
                if path.exists()
                else "create_file"
            ),
            target_path=str(path),
            language=language,
            content=content,
            content_hash=self._source_hash(content),
            explanation=explanation,
            warnings=self._string_list(
                response.get("warnings")
            ),
            original_source_hash=original_source_hash,
        )

    def revise_file(
        self,
        file_path: str,
        request: str,
    ) -> ProgrammingArtifact:
        request = request.strip()

        if not request:
            raise ProgrammingAgentError(
                "A solicitação de alteração não pode estar vazia."
            )

        path = self._resolve_existing_file(
            file_path
        )

        language = self._language_for_path(
            path
        )

        source = self._read_source(
            path
        )

        original_hash = self._source_hash(
            source
        )

        response = self._chat_json(
            REVISION_SYSTEM_PROMPT,
            (
                f"Arquivo: {path}\n"
                f"Linguagem: {language}\n"
                f"SHA-256 original: {original_hash}\n\n"
                f"Solicitação de alteração:\n{request}\n\n"
                "Conteúdo atual:\n"
                "--- INÍCIO DO ARQUIVO ---\n"
                f"{source}\n"
                "--- FIM DO ARQUIVO ---"
            ),
        )

        content = self._validate_generated_content(
            self._clean_text(
                response.get("content")
            ),
            target_path=path,
        )

        explanation = self._clean_text(
            response.get("explanation")
        )

        if not explanation:
            explanation = (
                "Arquivo revisado conforme a solicitação informada."
            )

        return ProgrammingArtifact(
            operation="replace_file",
            target_path=str(path),
            language=language,
            content=content,
            content_hash=self._source_hash(content),
            explanation=explanation,
            warnings=self._string_list(
                response.get("warnings")
            ),
            original_source_hash=original_hash,
        )