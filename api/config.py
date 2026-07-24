from __future__ import annotations

import ipaddress
import os
import secrets
import stat
from dataclasses import dataclass, field
from pathlib import Path

from app.config import BASE_DIR


API_VERSION = "1.0.0"
API_PREFIX = "/api/v1"


def _env_text(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    return value or default


def _env_optional_text(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default

    normalized = raw.strip().casefold()
    if normalized in {"1", "true", "yes", "sim", "on"}:
        return True
    if normalized in {"0", "false", "no", "nao", "não", "off"}:
        return False

    raise ValueError(f"A variável {name} deve representar verdadeiro ou falso.")


def _env_int(name: str, default: int, *, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default

    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"A variável {name} deve ser um número inteiro.") from error

    if not minimum <= value <= maximum:
        raise ValueError(
            f"A variável {name} deve estar entre {minimum} e {maximum}."
        )
    return value


def _env_csv(name: str) -> tuple[str, ...]:
    raw = os.getenv(name, "")
    return tuple(
        dict.fromkeys(
            item.strip()
            for item in raw.split(",")
            if item.strip()
        )
    )


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().casefold()
    if normalized in {"localhost", "::1"}:
        return True

    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


@dataclass(frozen=True, slots=True)
class APISettings:
    host: str = field(
        default_factory=lambda: _env_text("ALFRED_API_HOST", "127.0.0.1")
    )
    port: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_API_PORT",
            8765,
            minimum=1,
            maximum=65535,
        )
    )
    allow_remote: bool = field(
        default_factory=lambda: _env_bool("ALFRED_API_ALLOW_REMOTE", False)
    )
    api_key: str | None = field(
        default_factory=lambda: _env_optional_text("ALFRED_API_KEY")
    )
    api_key_path: Path = field(
        default_factory=lambda: Path(
            _env_text(
                "ALFRED_API_KEY_PATH",
                str(BASE_DIR / "data" / "api_key.txt"),
            )
        ).expanduser()
    )
    docs_enabled: bool = field(
        default_factory=lambda: _env_bool("ALFRED_API_DOCS_ENABLED", True)
    )
    allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: _env_csv("ALFRED_API_ALLOWED_ORIGINS")
    )
    requests_per_minute: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_API_REQUESTS_PER_MINUTE",
            120,
            minimum=1,
            maximum=100_000,
        )
    )
    max_request_bytes: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_API_MAX_REQUEST_BYTES",
            1_048_576,
            minimum=1_024,
            maximum=100_000_000,
        )
    )
    websocket_queue_size: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_API_WEBSOCKET_QUEUE_SIZE",
            256,
            minimum=8,
            maximum=10_000,
        )
    )
    websocket_heartbeat_seconds: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_API_WEBSOCKET_HEARTBEAT_SECONDS",
            20,
            minimum=5,
            maximum=300,
        )
    )
    log_level: str = field(
        default_factory=lambda: _env_text("ALFRED_API_LOG_LEVEL", "info").lower()
    )

    def __post_init__(self) -> None:
        host = self.host.strip()
        if not host:
            raise ValueError("ALFRED_API_HOST não pode ficar vazio.")

        if not self.allow_remote and not _is_loopback_host(host):
            raise ValueError(
                "A API só pode escutar localmente por padrão. "
                "Use 127.0.0.1/localhost ou defina "
                "ALFRED_API_ALLOW_REMOTE=true conscientemente."
            )

        if self.api_key is not None and len(self.api_key) < 16:
            raise ValueError("ALFRED_API_KEY deve ter pelo menos 16 caracteres.")

        allowed_log_levels = {"critical", "error", "warning", "info", "debug", "trace"}
        if self.log_level not in allowed_log_levels:
            raise ValueError(
                "ALFRED_API_LOG_LEVEL inválido. Use critical, error, warning, "
                "info, debug ou trace."
            )

        object.__setattr__(self, "host", host)
        object.__setattr__(self, "api_key_path", self.api_key_path.resolve())

    @property
    def trusted_hosts(self) -> tuple[str, ...]:
        if self.allow_remote:
            return ("*",)

        hosts = {"127.0.0.1", "localhost", "[::1]", "::1", "testserver"}
        hosts.add(self.host)
        return tuple(sorted(hosts))


def load_api_settings() -> APISettings:
    return APISettings()


def load_or_create_api_key(settings: APISettings) -> str:
    if settings.api_key is not None:
        return settings.api_key

    path = settings.api_key_path
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        key = path.read_text(encoding="utf-8").strip()
        if len(key) < 16:
            raise ValueError(
                f"A chave armazenada em {path} é inválida ou curta demais."
            )
        return key

    key = secrets.token_urlsafe(32)

    try:
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(key + "\n")
    except FileExistsError:
        key = path.read_text(encoding="utf-8").strip()

    try:
        os.chmod(path, stat.S_IREAD | stat.S_IWRITE)
    except OSError:
        pass

    return key
