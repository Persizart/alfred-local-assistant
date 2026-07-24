from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse


class WebAgentError(RuntimeError):
    """Erro ao preparar uma ação de navegação web."""


class FormattableBrowserResult(Protocol):
    def format_report(self) -> str:
        """Retorna um relatório textual da ação do navegador."""


class BrowserProvider(Protocol):
    def open_site(
        self,
        destination: str,
    ) -> FormattableBrowserResult:
        """Abre um destino no navegador padrão."""

    def search(
        self,
        query: str,
        *,
        engine: str = "google",
    ) -> FormattableBrowserResult:
        """Abre uma pesquisa no navegador padrão."""


@dataclass(frozen=True, slots=True)
class WebAction:
    action: str
    destination: str
    engine: str | None
    report: str

    def format_report(self) -> str:
        engine_text = (
            f"\nMecanismo: {self.engine}"
            if self.engine is not None
            else ""
        )

        return (
            f"Ação: {self.action}\n"
            f"Destino: {self.destination}"
            f"{engine_text}\n\n"
            f"{self.report}"
        )


class WebAgent:
    """
    Coordena ações seguras de navegação usando o BrowserTool já existente.

    Esta versão abre páginas e pesquisas no navegador padrão. Ela não lê o
    conteúdo das páginas, não coleta resultados e não deve ser apresentada
    como um agente de pesquisa autônoma.
    """

    ALLOWED_ENGINES = {
        "bing",
        "brave",
        "duckduckgo",
        "google",
    }

    BLOCKED_SCHEMES = {
        "data",
        "file",
        "ftp",
        "javascript",
        "powershell",
        "shell",
        "vbscript",
    }

    def __init__(
        self,
        browser: BrowserProvider,
    ) -> None:
        self.browser = browser

    def status(self) -> str:
        return (
            "Agente web disponível.\n"
            "Capacidades atuais:\n"
            "- abrir sites no navegador padrão;\n"
            "- abrir pesquisas públicas;\n"
            "- validar destinos e mecanismos permitidos.\n\n"
            "Limitação importante:\n"
            "- esta versão não lê páginas nem produz pesquisa autônoma; "
            "ela apenas abre o navegador."
        )

    @staticmethod
    def _clean_text(
        value: str,
        *,
        field_name: str,
    ) -> str:
        text = str(
            value
        ).strip()

        if not text:
            raise WebAgentError(
                f"O campo '{field_name}' não pode estar vazio."
            )

        if "\x00" in text:
            raise WebAgentError(
                f"O campo '{field_name}' contém caractere inválido."
            )

        return text

    def _validate_destination(
        self,
        destination: str,
    ) -> str:
        destination = self._clean_text(
            destination,
            field_name="destination",
        )

        parsed = urlparse(
            destination
        )

        scheme = parsed.scheme.casefold()

        if scheme in self.BLOCKED_SCHEMES:
            raise WebAgentError(
                f"O protocolo '{scheme}' não é permitido."
            )

        if scheme and scheme not in {
            "http",
            "https",
        }:
            raise WebAgentError(
                "Somente destinos HTTP ou HTTPS são permitidos."
            )

        if any(
            character in destination
            for character in (
                "\r",
                "\n",
            )
        ):
            raise WebAgentError(
                "O destino contém quebra de linha inválida."
            )

        return destination

    def _validate_engine(
        self,
        engine: str,
    ) -> str:
        engine = self._clean_text(
            engine,
            field_name="engine",
        ).casefold()

        if engine not in self.ALLOWED_ENGINES:
            allowed = ", ".join(
                sorted(
                    self.ALLOWED_ENGINES
                )
            )

            raise WebAgentError(
                "Mecanismo de pesquisa não permitido. "
                f"Opções: {allowed}."
            )

        return engine

    @staticmethod
    def _format_browser_result(
        result: FormattableBrowserResult,
    ) -> str:
        try:
            report = result.format_report()

        except Exception as error:
            raise WebAgentError(
                "O navegador retornou um resultado inválido: "
                f"{error}"
            ) from error

        report = str(
            report
        ).strip()

        if not report:
            raise WebAgentError(
                "O navegador retornou um relatório vazio."
            )

        return report

    def open_site(
        self,
        destination: str,
    ) -> WebAction:
        destination = self._validate_destination(
            destination
        )

        try:
            result = self.browser.open_site(
                destination
            )

        except Exception as error:
            raise WebAgentError(
                f"Não foi possível abrir o site: {error}"
            ) from error

        return WebAction(
            action="open_site",
            destination=destination,
            engine=None,
            report=self._format_browser_result(
                result
            ),
        )

    def search(
        self,
        query: str,
        *,
        engine: str = "google",
    ) -> WebAction:
        query = self._clean_text(
            query,
            field_name="query",
        )

        engine = self._validate_engine(
            engine
        )

        try:
            result = self.browser.search(
                query,
                engine=engine,
            )

        except Exception as error:
            raise WebAgentError(
                f"Não foi possível abrir a pesquisa: {error}"
            ) from error

        return WebAction(
            action="web_search",
            destination=query,
            engine=engine,
            report=self._format_browser_result(
                result
            ),
        )