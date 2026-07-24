from __future__ import annotations

from agents.programming_agent import (
    ProgrammingAgent,
    ProgrammingAgentError,
    ProgrammingAnalysis,
    ProgrammingArtifact,
)


class CodingAgentError(RuntimeError):
    """Erro ao executar uma tarefa pelo agente de código."""


class CodingAgent:
    """
    Fachada de compatibilidade para tarefas de programação.

    Toda a lógica de análise, geração e revisão permanece centralizada em
    ProgrammingAgent. Isso evita prompts duplicados, comportamentos divergentes
    e manutenção repetida entre coding_agent.py e programming_agent.py.
    """

    def __init__(
        self,
        programming_agent: ProgrammingAgent,
    ) -> None:
        self.programming_agent = programming_agent

    @staticmethod
    def _translate_error(
        error: ProgrammingAgentError,
    ) -> CodingAgentError:
        return CodingAgentError(str(error))

    def status(self) -> str:
        return (
            "Agente de código disponível.\n"
            "Capacidades:\n"
            "- analisar arquivos de código;\n"
            "- gerar propostas de arquivos completos;\n"
            "- revisar arquivos existentes;\n"
            "- validar sintaxe Python e JSON;\n"
            "- calcular SHA-256 do conteúdo analisado ou proposto.\n\n"
            "Segurança:\n"
            "- não grava arquivos automaticamente;\n"
            "- não executa código automaticamente;\n"
            "- reutiliza o ProgrammingAgent como núcleo único."
        )

    def analyze_file(
        self,
        file_path: str,
        *,
        instruction: str | None = None,
    ) -> ProgrammingAnalysis:
        try:
            return self.programming_agent.analyze_file(
                file_path,
                instruction=instruction,
            )

        except ProgrammingAgentError as error:
            raise self._translate_error(error) from error

    def generate_file(
        self,
        file_path: str,
        requirements: str,
        *,
        project_context: str | None = None,
    ) -> ProgrammingArtifact:
        try:
            return self.programming_agent.generate_file(
                file_path,
                requirements,
                project_context=project_context,
            )

        except ProgrammingAgentError as error:
            raise self._translate_error(error) from error

    def revise_file(
        self,
        file_path: str,
        request: str,
    ) -> ProgrammingArtifact:
        try:
            return self.programming_agent.revise_file(
                file_path,
                request,
            )

        except ProgrammingAgentError as error:
            raise self._translate_error(error) from error

    def analyze_report(
        self,
        file_path: str,
        *,
        instruction: str | None = None,
    ) -> str:
        result = self.analyze_file(
            file_path,
            instruction=instruction,
        )

        return result.format_report()

    def generate_report(
        self,
        file_path: str,
        requirements: str,
        *,
        project_context: str | None = None,
        include_content: bool = True,
    ) -> str:
        result = self.generate_file(
            file_path,
            requirements,
            project_context=project_context,
        )

        return result.format_report(
            include_content=include_content,
        )

    def revise_report(
        self,
        file_path: str,
        request: str,
        *,
        include_content: bool = True,
    ) -> str:
        result = self.revise_file(
            file_path,
            request,
        )

        return result.format_report(
            include_content=include_content,
        )
