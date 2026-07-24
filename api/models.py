from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )


class ErrorBody(StrictModel):
    code: str
    message: str
    request_id: str | None = None
    details: dict[str, Any] | list[Any] | None = None


class ErrorResponse(StrictModel):
    error: ErrorBody


class RootResponse(StrictModel):
    name: str
    api_version: str
    api_prefix: str
    docs_url: str | None
    health_url: str


class HealthResponse(StrictModel):
    status: Literal["ok", "starting", "stopping", "error"]
    app_name: str
    api_version: str
    model: str
    started_at: str
    uptime_seconds: float
    request_id: str


class ReadyResponse(StrictModel):
    ready: bool
    request_id: str


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=20_000)


class ChatResponse(StrictModel):
    response: str
    created_at: str = Field(default_factory=utc_now_iso)
    request_id: str


class MessageItem(StrictModel):
    role: Literal["user", "assistant"]
    content: str


class MemoryMessagesResponse(StrictModel):
    messages: list[MessageItem]
    count: int
    limit: int
    request_id: str


class OperationResponse(StrictModel):
    ok: bool = True
    message: str
    request_id: str
    data: dict[str, Any] | list[Any] | None = None


class ProviderStatusResponse(StrictModel):
    providers: list[str]
    preferred_order: list[str]
    health: dict[str, Any]
    last_route: str
    request_id: str


class TaskCreateRequest(StrictModel):
    user_request: str = Field(min_length=1, max_length=20_000)
    context: str | None = Field(default=None, max_length=40_000)


class TaskExecuteRequest(StrictModel):
    until_blocked: bool = True
    max_steps: int = Field(default=50, ge=1, le=500)


class TaskApproveRequest(StrictModel):
    approved_by: str = Field(default="api_user", min_length=1, max_length=200)
    ttl_seconds: int | None = Field(default=None, ge=1, le=86_400)


class TaskReasonRequest(StrictModel):
    reason: str = Field(min_length=1, max_length=2_000)


class TaskResponse(StrictModel):
    task: dict[str, Any]
    request_id: str


class TaskListResponse(StrictModel):
    tasks: list[dict[str, Any]]
    count: int
    limit: int
    offset: int
    request_id: str


class ProcessItem(StrictModel):
    process_id: int = Field(ge=0)
    name: str
    username: str | None = None
    status: str
    cpu_percent: float = Field(ge=0)
    memory_bytes: int = Field(ge=0)
    memory_percent: float = Field(ge=0)
    thread_count: int | None = Field(default=None, ge=0)
    create_time: float = Field(gt=0)
    started_at: str
    executable: str | None = None


class ProcessStatusResponse(StrictModel):
    available: bool
    capabilities: list[str]
    protections: list[str]
    request_id: str


class ProcessListResponse(StrictModel):
    processes: list[ProcessItem]
    count: int = Field(ge=0)
    scanned_processes: int = Field(ge=0)
    skipped_processes: int = Field(ge=0)
    query: str | None = None
    sort_by: Literal[
        "cpu",
        "memory",
        "memory_percent",
        "name",
        "pid",
        "started",
    ]
    descending: bool
    truncated: bool
    request_id: str


class ProcessInformationResponse(StrictModel):
    process: ProcessItem
    request_id: str


class ProcessMonitorRequest(StrictModel):
    duration_seconds: float = Field(default=5.0, gt=0, le=300.0)
    interval_seconds: float = Field(default=1.0, ge=0.2, le=300.0)

    @model_validator(mode="after")
    def validate_interval(self) -> ProcessMonitorRequest:
        if self.interval_seconds > self.duration_seconds:
            raise ValueError(
                "interval_seconds não pode ser maior que duration_seconds."
            )
        return self


class ProcessSampleItem(StrictModel):
    captured_at: str
    cpu_percent: float = Field(ge=0)
    memory_bytes: int = Field(ge=0)
    memory_percent: float = Field(ge=0)
    status: str


class ProcessMonitorResponse(StrictModel):
    process_id: int = Field(ge=0)
    name: str
    duration_seconds: float = Field(gt=0)
    interval_seconds: float = Field(gt=0)
    samples: list[ProcessSampleItem]
    ended_early: bool
    request_id: str


class ProcessTerminateRequest(StrictModel):
    confirmed: bool = False
    force: bool = False
    expected_create_time: float | None = Field(default=None, gt=0)


class ProcessAuthorizationResponse(StrictModel):
    confirmation_required: Literal[True] = True
    authorization_id: str | None = None
    process_id: int = Field(ge=0)
    process_name: str
    reason: str
    expected_create_time: float = Field(gt=0)
    request_id: str


class ProcessTerminationResponse(StrictModel):
    process_id: int = Field(ge=0)
    name: str
    force: bool
    terminated: bool
    exit_code: int | None = None
    request_id: str


class ModeStatusResponse(StrictModel):
    preference: Literal["auto", "offline", "online"]
    effective_mode: Literal["offline", "online"]
    internet: dict[str, Any]
    automatic_detection: bool
    monitor_running: bool
    local_llm_preferred: bool
    remote_llm_enabled: bool
    online_tools_available: bool
    updated_at: str
    request_id: str


class ModePreferenceRequest(StrictModel):
    preference: Literal["auto", "offline", "online"]


class PrivacyCheckRequest(StrictModel):
    text: str = Field(min_length=1, max_length=40_000)
    online_action: Literal[
        "public_search",
        "open_public_site",
        "remote_llm",
        "external_tts",
        "external_stt",
        "generic_network",
    ] = "generic_network"
    confirmed_online: bool = False
    contains_file_content: bool = False
    contains_memory: bool = False
    contains_personal_data: bool = False
    force_connectivity_check: bool = False


class PrivacyDecisionResponse(StrictModel):
    preference: Literal["auto", "offline", "online"]
    effective_mode: Literal["offline", "online"]
    internet: dict[str, Any]
    privacy: dict[str, Any]
    online_allowed: bool
    local_only: bool
    provider_scope: str
    reasons: list[str]
    request_id: str

class EventMessage(StrictModel):
    event_id: str
    sequence: int
    event_type: str
    created_at: str
    request_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class AuthorizationDecisionRequest(StrictModel):
    approved_by: str = Field(default="desktop_user", min_length=1, max_length=200)
    ttl_seconds: int | None = Field(default=None, ge=1, le=86_400)
    reason: str | None = Field(default=None, max_length=2_000)


class AuthorizationListResponse(StrictModel):
    authorizations: list[dict[str, Any]]
    count: int = Field(ge=0)
    request_id: str


class HistoryResponse(StrictModel):
    items: list[dict[str, Any]]
    count: int = Field(ge=0)
    category: Literal["all", "conversation", "memory", "tasks", "audit"]
    request_id: str


class RuntimeSettingsRequest(StrictModel):
    mode_preference: Literal["auto", "offline", "online"] | None = None
    provider_order: list[Literal["ollama", "lm_studio", "vllm"]] | None = None

    @model_validator(mode="after")
    def validate_provider_order(self) -> "RuntimeSettingsRequest":
        if self.provider_order is not None:
            if not self.provider_order:
                raise ValueError("provider_order não pode ficar vazio.")
            if len(self.provider_order) != len(set(self.provider_order)):
                raise ValueError("provider_order não pode conter duplicatas.")
        return self


class RuntimeSettingsResponse(StrictModel):
    mode_preference: Literal["auto", "offline", "online"]
    effective_mode: Literal["offline", "online"]
    provider_order: list[str]
    providers: list[str]
    models: dict[str, str]
    restart_required_fields: list[str]
    persisted_at: str | None = None
    request_id: str


class RuntimeStatusResponse(StrictModel):
    api_ready: bool
    model: str
    provider_route: str | None = None
    mode: dict[str, Any]
    pending_authorizations: int = Field(ge=0)
    process: dict[str, Any]
    request_id: str
