from __future__ import annotations

import re
import webbrowser
from dataclasses import dataclass
from urllib.parse import quote_plus, urlparse


class BrowserError(RuntimeError):
    """Erro ao preparar ou abrir um endereço no navegador."""


@dataclass(slots=True)
class BrowserResult:
    action: str
    target: str
    url: str
    opened: bool

    def format_report(self) -> str:
        return (
            f"Ação: {self.action}\n"
            f"Destino: {self.target}\n"
            f"Endereço: {self.url}\n"
            f"Navegador acionado: {'sim' if self.opened else 'não'}"
        )


class BrowserTool:
    def __init__(self) -> None:
        self.site_aliases = {
            "youtube": "https://www.youtube.com",
            "you tube": "https://www.youtube.com",
            "google": "https://www.google.com",
            "gmail": "https://mail.google.com",
            "github": "https://github.com",
            "git hub": "https://github.com",
            "chatgpt": "https://chatgpt.com",
            "chat gpt": "https://chatgpt.com",
            "stackoverflow": "https://stackoverflow.com",
            "stack overflow": "https://stackoverflow.com",
            "reddit": "https://www.reddit.com",
            "amazon": "https://www.amazon.com.br",
            "mercado livre": "https://www.mercadolivre.com.br",
            "netflix": "https://www.netflix.com",
            "twitch": "https://www.twitch.tv",
            "spotify": "https://open.spotify.com",
            "whatsapp": "https://web.whatsapp.com",
            "whatsapp web": "https://web.whatsapp.com",
            "discord": "https://discord.com/app",
            "facebook": "https://www.facebook.com",
            "instagram": "https://www.instagram.com",
            "x": "https://x.com",
            "twitter": "https://x.com",
        }

        self.search_engines = {
            "google": "https://www.google.com/search?q={query}",
            "bing": "https://www.bing.com/search?q={query}",
            "duckduckgo": "https://duckduckgo.com/?q={query}",
            "duck duck go": "https://duckduckgo.com/?q={query}",
        }

    @staticmethod
    def _normalize_name(value: str) -> str:
        return " ".join(value.strip().casefold().split())

    @staticmethod
    def _looks_like_domain(value: str) -> bool:
        domain_pattern = re.compile(
            r"^(?:[a-z0-9-]+\.)+[a-z]{2,}"
            r"(?::\d{1,5})?"
            r"(?:[/?#].*)?$",
            flags=re.IGNORECASE,
        )

        return bool(domain_pattern.match(value.strip()))

    @staticmethod
    def _validate_url(url: str) -> str:
        parsed = urlparse(url)

        if parsed.scheme not in {"http", "https"}:
            raise BrowserError(
                "Somente endereços HTTP ou HTTPS são permitidos."
            )

        if not parsed.hostname:
            raise BrowserError(
                "O endereço informado não possui um domínio válido."
            )

        return url

    def resolve_site(self, destination: str) -> str:
        destination = destination.strip()

        if not destination:
            raise BrowserError(
                "O destino do site não pode estar vazio."
            )

        normalized = self._normalize_name(destination)

        alias_url = self.site_aliases.get(normalized)

        if alias_url:
            return alias_url

        if destination.lower().startswith(("http://", "https://")):
            return self._validate_url(destination)

        if self._looks_like_domain(destination):
            return self._validate_url(
                f"https://{destination}"
            )

        raise BrowserError(
            "Não reconheci esse destino como site ou endereço. "
            "Use o nome de um site conhecido ou informe o domínio, "
            "por exemplo: youtube, github.com ou https://exemplo.com."
        )

    def open_site(self, destination: str) -> BrowserResult:
        url = self.resolve_site(destination)

        try:
            opened = webbrowser.open(
                url,
                new=2,
                autoraise=True,
            )

        except webbrowser.Error as error:
            raise BrowserError(
                f"Não foi possível abrir o navegador: {error}"
            ) from error

        return BrowserResult(
            action="abrir_site",
            target=destination,
            url=url,
            opened=bool(opened),
        )

    def search(
        self,
        query: str,
        *,
        engine: str = "google",
    ) -> BrowserResult:
        query = query.strip()

        if not query:
            raise BrowserError(
                "O texto da pesquisa não pode estar vazio."
            )

        normalized_engine = self._normalize_name(engine)

        template = self.search_engines.get(
            normalized_engine,
        )

        if template is None:
            available = ", ".join(
                sorted(self.search_engines)
            )

            raise BrowserError(
                "Mecanismo de pesquisa desconhecido. "
                f"Disponíveis: {available}"
            )

        encoded_query = quote_plus(query)
        url = template.format(query=encoded_query)

        try:
            opened = webbrowser.open(
                url,
                new=2,
                autoraise=True,
            )

        except webbrowser.Error as error:
            raise BrowserError(
                f"Não foi possível abrir a pesquisa: {error}"
            ) from error

        return BrowserResult(
            action="pesquisa_web",
            target=query,
            url=url,
            opened=bool(opened),
        )

    def available_sites(self) -> list[str]:
        return sorted(self.site_aliases)

    def available_search_engines(self) -> list[str]:
        return sorted(self.search_engines)