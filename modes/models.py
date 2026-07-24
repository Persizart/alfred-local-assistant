from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class InternetState(StrEnum):
    UNKNOWN = "unknown"
    ONLINE = "online"
    OFFLINE = "offline"


class ModePreference(StrEnum):
    AUTO = "auto"
    OFFLINE = "offline"
    ONLINE = "online"


class EffectiveMode(StrEnum):
    OFFLINE = "offline"
    ONLINE = "online"


class PrivacyLevel(StrEnum):
    PUBLIC = "public"
    PERSONAL = "personal"
    SENSITIVE = "sensitive"
    SECRET = "secret"


class OnlineAction(StrEnum):
    PUBLIC_SEARCH = "public_search"
    OPEN_PUBLIC_SITE = "open_public_site"
    REMOTE_LLM = "remote_llm"
    EXTERNAL_TTS = "external_tts"
    EXTERNAL_STT = "external_stt"
    GENERIC_NETWORK = "generic_network"


class OnlineUseDecision(StrEnum):
    ALLOW_ONLINE = "allow_online"
    LOCAL_ONLY = "local_only"
    REQUIRE_CONFIRMATION = "require_confirmation"
    BLOCK_ONLINE = "block_online"


@dataclass(frozen=True, slots=True)
class NetworkEndpoint:
    host: str
    port: int

    def __post_init__(self) -> None:
        host = str(self.host).strip()
        port = int(self.port)

        if not host:
            raise ValueError("host não pode estar vazio.")

        if port < 1 or port > 65_535:
            raise ValueError("port deve estar entre 1 e 65535.")

        object.__setattr__(self, "host", host)
        object.__setattr__(self, "port", port)

    @property
    def label(self) -> str:
        return f"{self.host}:{self.port}"


@dataclass(frozen=True, slots=True)
class InternetCheckResult:
    state: InternetState
    checked_at: str
    latency_ms: float | None
    endpoint: str | None
    error: str | None
    consecutive_successes: int
    consecutive_failures: int
    cached: bool = False

    @property
    def online(self) -> bool:
        return self.state == InternetState.ONLINE

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "online": self.online,
            "checked_at": self.checked_at,
            "latency_ms": self.latency_ms,
            "endpoint": self.endpoint,
            "error": self.error,
            "consecutive_successes": self.consecutive_successes,
            "consecutive_failures": self.consecutive_failures,
            "cached": self.cached,
        }

    def format_report(self) -> str:
        latency = (
            f"{self.latency_ms:.1f} ms"
            if self.latency_ms is not None
            else "(não disponível)"
        )
        return (
            f"Internet: {self.state.value}\n"
            f"Verificado em: {self.checked_at}\n"
            f"Destino: {self.endpoint or '(nenhum)'}\n"
            f"Latência: {latency}\n"
            f"Erro: {self.error or '(nenhum)'}\n"
            f"Resultado em cache: {'sim' if self.cached else 'não'}"
        )


@dataclass(frozen=True, slots=True)
class PrivacyContext:
    contains_file_content: bool = False
    contains_memory: bool = False
    contains_personal_data: bool = False
    user_confirmed_online: bool = False
    source: str = "conversation"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PrivacyDecision:
    action: OnlineAction
    level: PrivacyLevel
    decision: OnlineUseDecision
    reasons: tuple[str, ...]
    detected_categories: tuple[str, ...]
    user_confirmation_used: bool = False

    @property
    def online_allowed(self) -> bool:
        return self.decision == OnlineUseDecision.ALLOW_ONLINE

    @property
    def requires_confirmation(self) -> bool:
        return self.decision == OnlineUseDecision.REQUIRE_CONFIRMATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.value,
            "level": self.level.value,
            "decision": self.decision.value,
            "online_allowed": self.online_allowed,
            "requires_confirmation": self.requires_confirmation,
            "reasons": list(self.reasons),
            "detected_categories": list(self.detected_categories),
            "user_confirmation_used": self.user_confirmation_used,
        }

    def format_report(self) -> str:
        return (
            f"Ação online: {self.action.value}\n"
            f"Nível de privacidade: {self.level.value}\n"
            f"Decisão: {self.decision.value}\n"
            f"Motivos: {', '.join(self.reasons) or '(nenhum)'}\n"
            "Categorias detectadas: "
            f"{', '.join(self.detected_categories) or '(nenhuma)'}"
        )


@dataclass(frozen=True, slots=True)
class ModeDecision:
    preference: ModePreference
    effective_mode: EffectiveMode
    internet: InternetCheckResult
    privacy: PrivacyDecision
    online_allowed: bool
    local_only: bool
    provider_scope: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "preference": self.preference.value,
            "effective_mode": self.effective_mode.value,
            "internet": self.internet.to_dict(),
            "privacy": self.privacy.to_dict(),
            "online_allowed": self.online_allowed,
            "local_only": self.local_only,
            "provider_scope": self.provider_scope,
            "reasons": list(self.reasons),
        }

    def format_report(self) -> str:
        return (
            f"Preferência: {self.preference.value}\n"
            f"Modo efetivo: {self.effective_mode.value}\n"
            f"Internet: {self.internet.state.value}\n"
            f"Uso online permitido: {'sim' if self.online_allowed else 'não'}\n"
            f"Somente local: {'sim' if self.local_only else 'não'}\n"
            f"Escopo de provedor: {self.provider_scope}\n"
            f"Privacidade: {self.privacy.decision.value}\n"
            f"Motivos: {', '.join(self.reasons) or '(nenhum)'}"
        )


@dataclass(frozen=True, slots=True)
class ModeStatus:
    preference: ModePreference
    effective_mode: EffectiveMode
    internet: InternetCheckResult
    automatic_detection: bool
    monitor_running: bool
    local_llm_preferred: bool
    remote_llm_enabled: bool
    online_tools_available: bool
    updated_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preference": self.preference.value,
            "effective_mode": self.effective_mode.value,
            "internet": self.internet.to_dict(),
            "automatic_detection": self.automatic_detection,
            "monitor_running": self.monitor_running,
            "local_llm_preferred": self.local_llm_preferred,
            "remote_llm_enabled": self.remote_llm_enabled,
            "online_tools_available": self.online_tools_available,
            "updated_at": self.updated_at,
        }

    def format_report(self) -> str:
        return (
            "Modos de operação do Alfred\n"
            f"Preferência: {self.preference.value}\n"
            f"Modo efetivo: {self.effective_mode.value}\n"
            f"Internet: {self.internet.state.value}\n"
            "Detecção automática: "
            f"{'ativa' if self.automatic_detection else 'inativa'}\n"
            f"Monitor em execução: {'sim' if self.monitor_running else 'não'}\n"
            f"LLM local preferido: {'sim' if self.local_llm_preferred else 'não'}\n"
            f"LLM remoto habilitado: {'sim' if self.remote_llm_enabled else 'não'}\n"
            "Ferramentas online disponíveis: "
            f"{'sim' if self.online_tools_available else 'não'}"
        )
