from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class SecurityAgentError(RuntimeError):
    """Erro ao executar uma verificação de segurança."""


class FormattableResult(Protocol):
    def format_report(self) -> str:
        """Retorna um relatório textual da verificação."""


class HeuristicScanner(Protocol):
    def scan(
        self,
        file_path: str,
    ) -> FormattableResult:
        """Executa uma análise heurística local."""


class DefenderScannerProtocol(Protocol):
    def scan(
        self,
        file_path: str,
    ) -> FormattableResult:
        """Executa uma verificação com o Microsoft Defender."""


@dataclass(frozen=True, slots=True)
class SecurityAnalysis:
    file_path: str
    heuristic_report: str | None
    defender_report: str | None
    conclusion: str

    def format_report(self) -> str:
        sections: list[str] = [
            f"Arquivo: {self.file_path}",
        ]

        if self.heuristic_report is not None:
            sections.append(
                "=== ANÁLISE HEURÍSTICA LOCAL ===\n\n"
                f"{self.heuristic_report}"
            )

        if self.defender_report is not None:
            sections.append(
                "=== MICROSOFT DEFENDER ===\n\n"
                f"{self.defender_report}"
            )

        sections.append(
            "=== CONCLUSÃO ===\n\n"
            f"{self.conclusion}"
        )

        return "\n\n".join(
            sections
        )


class SecurityAgent:
    """
    Coordena as ferramentas de segurança já existentes no Alfred.

    O agente não remove arquivos, não altera configurações do Windows,
    não desativa proteções e não executa conteúdo analisado.
    """

    def __init__(
        self,
        heuristic_scanner: HeuristicScanner,
        defender_scanner: DefenderScannerProtocol,
        *,
        allowed_roots: list[Path] | None = None,
    ) -> None:
        self.heuristic_scanner = heuristic_scanner
        self.defender_scanner = defender_scanner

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

    def status(self) -> str:
        return (
            "Agente de segurança disponível.\n"
            "Capacidades:\n"
            "- análise heurística local;\n"
            "- verificação com Microsoft Defender;\n"
            "- relatório combinado.\n\n"
            "Restrições:\n"
            "- não executa o arquivo analisado;\n"
            "- não remove arquivos automaticamente;\n"
            "- não desativa antivírus, firewall ou proteções do sistema."
        )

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

    def _resolve_file(
        self,
        file_path: str,
    ) -> Path:
        try:
            path = (
                Path(file_path)
                .expanduser()
                .resolve(
                    strict=True
                )
            )

        except (OSError, RuntimeError) as error:
            raise SecurityAgentError(
                f"Não foi possível resolver o arquivo: {error}"
            ) from error

        if not path.is_file():
            raise SecurityAgentError(
                "O caminho informado não é um arquivo."
            )

        if not self._is_allowed_path(path):
            raise SecurityAgentError(
                "O arquivo deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        return path

    @staticmethod
    def _format_tool_result(
        result: FormattableResult,
    ) -> str:
        try:
            report = result.format_report()

        except Exception as error:
            raise SecurityAgentError(
                "A ferramenta de segurança retornou "
                f"um resultado inválido: {error}"
            ) from error

        report = str(
            report
        ).strip()

        if not report:
            raise SecurityAgentError(
                "A ferramenta de segurança retornou "
                "um relatório vazio."
            )

        return report

    def heuristic_scan(
        self,
        file_path: str,
    ) -> SecurityAnalysis:
        path = self._resolve_file(
            file_path
        )

        try:
            result = self.heuristic_scanner.scan(
                str(path)
            )

        except Exception as error:
            raise SecurityAgentError(
                f"A análise heurística falhou: {error}"
            ) from error

        report = self._format_tool_result(
            result
        )

        return SecurityAnalysis(
            file_path=str(path),
            heuristic_report=report,
            defender_report=None,
            conclusion=(
                "A análise heurística procura padrões suspeitos, "
                "mas um alerta isolado não confirma que o arquivo "
                "seja malicioso."
            ),
        )

    def defender_scan(
        self,
        file_path: str,
    ) -> SecurityAnalysis:
        path = self._resolve_file(
            file_path
        )

        try:
            result = self.defender_scanner.scan(
                str(path)
            )

        except Exception as error:
            raise SecurityAgentError(
                f"A verificação do Microsoft Defender falhou: {error}"
            ) from error

        report = self._format_tool_result(
            result
        )

        return SecurityAnalysis(
            file_path=str(path),
            heuristic_report=None,
            defender_report=report,
            conclusion=(
                "O Microsoft Defender procura ameaças conhecidas. "
                "Um resultado limpo reduz o risco, mas não oferece "
                "garantia absoluta de segurança."
            ),
        )

    def full_scan(
        self,
        file_path: str,
    ) -> SecurityAnalysis:
        path = self._resolve_file(
            file_path
        )

        try:
            heuristic_result = (
                self.heuristic_scanner.scan(
                    str(path)
                )
            )

            defender_result = (
                self.defender_scanner.scan(
                    str(path)
                )
            )

        except Exception as error:
            raise SecurityAgentError(
                f"A verificação completa falhou: {error}"
            ) from error

        heuristic_report = (
            self._format_tool_result(
                heuristic_result
            )
        )

        defender_report = (
            self._format_tool_result(
                defender_result
            )
        )

        return SecurityAnalysis(
            file_path=str(path),
            heuristic_report=heuristic_report,
            defender_report=defender_report,
            conclusion=(
                "A análise heurística procura sinais suspeitos, "
                "enquanto o Microsoft Defender procura ameaças "
                "conhecidas. Nenhuma verificação isolada oferece "
                "garantia absoluta; arquivos duvidosos não devem "
                "ser executados."
            ),
        )
