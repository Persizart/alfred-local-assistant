from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


BASE_DIR = Path(__file__).resolve().parents[1]


def _load_local_env(path: Path) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, raw_value = line.split("=", 1)
        name = name.strip()
        value = raw_value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        if name:
            os.environ.setdefault(name, value)


_load_local_env(BASE_DIR / ".env")


def _env_text(
    name: str,
    default: str,
) -> str:
    value = os.getenv(
        name,
        default,
    ).strip()

    return value or default


def _env_optional_text(
    name: str,
) -> str | None:
    value = os.getenv(
        name,
        "",
    ).strip()

    return value or None


def _env_bool(
    name: str,
    default: bool,
) -> bool:
    raw_value = os.getenv(
        name
    )

    if raw_value is None:
        return default

    normalized = raw_value.strip().casefold()

    if normalized in {
        "1",
        "true",
        "yes",
        "sim",
        "on",
    }:
        return True

    if normalized in {
        "0",
        "false",
        "no",
        "nao",
        "não",
        "off",
    }:
        return False

    raise ValueError(
        f"A variável {name} deve representar verdadeiro ou falso."
    )


def _env_int(
    name: str,
    default: int,
    *,
    minimum: int,
) -> int:
    raw_value = os.getenv(
        name
    )

    if raw_value is None:
        return default

    try:
        value = int(
            raw_value
        )

    except ValueError as error:
        raise ValueError(
            f"A variável {name} deve ser um número inteiro."
        ) from error

    if value < minimum:
        raise ValueError(
            f"A variável {name} deve ser maior ou igual a {minimum}."
        )

    return value


def _env_float(
    name: str,
    default: float,
    *,
    minimum: float,
) -> float:
    raw_value = os.getenv(
        name
    )

    if raw_value is None:
        return default

    try:
        value = float(
            raw_value
        )

    except ValueError as error:
        raise ValueError(
            f"A variável {name} deve ser um número."
        ) from error

    if value < minimum:
        raise ValueError(
            f"A variável {name} deve ser maior ou igual a {minimum}."
        )

    return value


def _env_path(
    name: str,
    default: Path,
) -> Path:
    raw_value = os.getenv(
        name
    )

    value = (
        Path(
            raw_value
        )
        if raw_value is not None
        and raw_value.strip()
        else default
    )

    return value.expanduser()


def _env_provider_order() -> tuple[str, ...]:
    raw_value = _env_text(
        "ALFRED_LLM_PROVIDER_ORDER",
        "ollama,lm_studio,vllm",
    )

    providers = tuple(
        dict.fromkeys(
            item.strip()
            for item in raw_value.split(
                ","
            )
            if item.strip()
        )
    )

    allowed = {
        "ollama",
        "lm_studio",
        "vllm",
    }
    invalid = [
        provider
        for provider in providers
        if provider not in allowed
    ]

    if invalid:
        raise ValueError(
            "Provedores inválidos em ALFRED_LLM_PROVIDER_ORDER: "
            + ", ".join(
                invalid
            )
        )

    if not providers:
        raise ValueError(
            "ALFRED_LLM_PROVIDER_ORDER não pode ficar vazio."
        )

    return providers


def _ollama_base_url(
    chat_url: str,
) -> str:
    parts = urlsplit(
        chat_url
    )

    if parts.scheme not in {
        "http",
        "https",
    } or not parts.netloc:
        raise ValueError(
            "ALFRED_OLLAMA_URL deve usar HTTP ou HTTPS."
        )

    return urlunsplit(
        (
            parts.scheme,
            parts.netloc,
            "",
            "",
            "",
        )
    ).rstrip(
        "/"
    )


@dataclass(frozen=True, slots=True)
class Settings:
    app_name: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_APP_NAME",
            "Alfred",
        )
    )

    # Configurações antigas preservadas.
    model_name: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_MODEL",
            "qwen3:8b",
        )
    )
    ollama_url: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_OLLAMA_URL",
            "http://127.0.0.1:11434/api/chat",
        )
    )
    request_timeout_seconds: float = field(
        default_factory=lambda: _env_float(
            "ALFRED_REQUEST_TIMEOUT_SECONDS",
            180.0,
            minimum=1.0,
        )
    )
    max_history_messages: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_MAX_HISTORY_MESSAGES",
            30,
            minimum=1,
        )
    )
    data_dir: Path = field(
        default_factory=lambda: _env_path(
            "ALFRED_DATA_DIR",
            BASE_DIR
            / "data",
        )
    )
    elevenlabs_api_key: str | None = field(
        default_factory=lambda: _env_optional_text(
            "ELEVENLABS_API_KEY"
        )
    )
    elevenlabs_voice_id: str = field(
        default_factory=lambda: _env_text(
            "ELEVENLABS_VOICE_ID",
            "",
        )
    )
    elevenlabs_model_id: str = field(
        default_factory=lambda: _env_text(
            "ELEVENLABS_MODEL_ID",
            "eleven_multilingual_v2",
        )
    )
    elevenlabs_base_url: str = field(
        default_factory=lambda: _env_text(
            "ELEVENLABS_BASE_URL",
            "https://api.elevenlabs.io",
        )
    )
    elevenlabs_timeout_seconds: float = field(
        default_factory=lambda: _env_float(
            "ELEVENLABS_TIMEOUT_SECONDS",
            60.0,
            minimum=1.0,
        )
    )

    # RAG e auditoria já utilizados pelo orquestrador.
    embedding_model_name: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_EMBEDDING_MODEL",
            "embeddinggemma",
        )
    )
    embedding_timeout_seconds: float = field(
        default_factory=lambda: _env_float(
            "ALFRED_EMBEDDING_TIMEOUT_SECONDS",
            120.0,
            minimum=1.0,
        )
    )
    rag_collection: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_RAG_COLLECTION",
            "alfred_documents",
        )
    )
    rag_chunk_size_chars: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_CHUNK_SIZE_CHARS",
            1_200,
            minimum=100,
        )
    )
    rag_overlap_chars: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_OVERLAP_CHARS",
            200,
            minimum=0,
        )
    )
    rag_min_chunk_chars: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_MIN_CHUNK_CHARS",
            80,
            minimum=1,
        )
    )
    rag_top_k: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_TOP_K",
            5,
            minimum=1,
        )
    )
    rag_minimum_score: float = field(
        default_factory=lambda: _env_float(
            "ALFRED_RAG_MINIMUM_SCORE",
            0.25,
            minimum=0.0,
        )
    )
    rag_max_context_chars: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_MAX_CONTEXT_CHARS",
            12_000,
            minimum=100,
        )
    )
    rag_embedding_batch_size: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_RAG_EMBEDDING_BATCH_SIZE",
            16,
            minimum=1,
        )
    )

    # Provedores de LLM.
    llm_provider_order: tuple[str, ...] = field(
        default_factory=_env_provider_order
    )
    ollama_enabled: bool = field(
        default_factory=lambda: _env_bool(
            "ALFRED_OLLAMA_ENABLED",
            True,
        )
    )
    lm_studio_enabled: bool = field(
        default_factory=lambda: _env_bool(
            "ALFRED_LM_STUDIO_ENABLED",
            True,
        )
    )
    vllm_enabled: bool = field(
        default_factory=lambda: _env_bool(
            "ALFRED_VLLM_ENABLED",
            True,
        )
    )

    lm_studio_url: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_LM_STUDIO_URL",
            "http://127.0.0.1:1234/v1",
        )
    )
    lm_studio_model: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_LM_STUDIO_MODEL",
            "local-model",
        )
    )
    lm_studio_api_key: str | None = field(
        default_factory=lambda: _env_optional_text(
            "ALFRED_LM_STUDIO_API_KEY"
        )
    )

    vllm_url: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_VLLM_URL",
            "http://127.0.0.1:8000/v1",
        )
    )
    vllm_model: str = field(
        default_factory=lambda: _env_text(
            "ALFRED_VLLM_MODEL",
            "local-model",
        )
    )
    vllm_api_key: str | None = field(
        default_factory=lambda: _env_optional_text(
            "ALFRED_VLLM_API_KEY"
        )
    )

    llm_health_cache_seconds: float = field(
        default_factory=lambda: _env_float(
            "ALFRED_LLM_HEALTH_CACHE_SECONDS",
            10.0,
            minimum=0.0,
        )
    )
    llm_health_workers: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_LLM_HEALTH_WORKERS",
            3,
            minimum=1,
        )
    )
    llm_allow_degraded: bool = field(
        default_factory=lambda: _env_bool(
            "ALFRED_LLM_ALLOW_DEGRADED",
            True,
        )
    )
    llm_context_tokens: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_LLM_CONTEXT_TOKENS",
            8_192,
            minimum=256,
        )
    )
    llm_reserved_completion_tokens: int = field(
        default_factory=lambda: _env_int(
            "ALFRED_LLM_RESERVED_COMPLETION_TOKENS",
            1_024,
            minimum=1,
        )
    )

    def __post_init__(
        self,
    ) -> None:
        if (
            self.rag_overlap_chars
            >= self.rag_chunk_size_chars
        ):
            raise ValueError(
                "rag_overlap_chars deve ser menor que rag_chunk_size_chars."
            )

        if (
            self.rag_min_chunk_chars
            > self.rag_chunk_size_chars
        ):
            raise ValueError(
                "rag_min_chunk_chars não pode ser maior "
                "que rag_chunk_size_chars."
            )

        if self.rag_minimum_score > 1.0:
            raise ValueError(
                "rag_minimum_score deve estar entre 0 e 1."
            )

        if (
            self.llm_reserved_completion_tokens
            >= self.llm_context_tokens
        ):
            raise ValueError(
                "llm_reserved_completion_tokens deve ser menor "
                "que llm_context_tokens."
            )

        enabled = {
            "ollama": self.ollama_enabled,
            "lm_studio": self.lm_studio_enabled,
            "vllm": self.vllm_enabled,
        }

        if not any(
            enabled.get(
                provider,
                False,
            )
            for provider in self.llm_provider_order
        ):
            raise ValueError(
                "Pelo menos um provedor da ordem configurada "
                "deve estar habilitado."
            )

    @property
    def ollama_base_url(
        self,
    ) -> str:
        return _ollama_base_url(
            self.ollama_url
        )

    @property
    def database_path(
        self,
    ) -> Path:
        return _env_path(
            "ALFRED_DATABASE_PATH",
            self.data_dir
            / "alfred.db",
        )

    @property
    def task_database_path(
        self,
    ) -> Path:
        return _env_path(
            "ALFRED_TASK_DATABASE_PATH",
            self.data_dir
            / "tasks.db",
        )

    @property
    def vector_database_path(
        self,
    ) -> Path:
        return _env_path(
            "ALFRED_VECTOR_DATABASE_PATH",
            self.data_dir
            / "vectors.db",
        )

    @property
    def audit_log_path(
        self,
    ) -> Path:
        return _env_path(
            "ALFRED_AUDIT_LOG_PATH",
            self.data_dir
            / "audit.jsonl",
        )

    @property
    def enabled_llm_providers(
        self,
    ) -> tuple[str, ...]:
        enabled = {
            "ollama": self.ollama_enabled,
            "lm_studio": self.lm_studio_enabled,
            "vllm": self.vllm_enabled,
        }

        return tuple(
            provider
            for provider in self.llm_provider_order
            if enabled[
                provider
            ]
        )


settings = Settings()
settings.data_dir.mkdir(
    parents=True,
    exist_ok=True,
)
