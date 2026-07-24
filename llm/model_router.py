from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Iterable, Mapping, Sequence

from llm.provider import (
    ChatRequest,
    ChatResponse,
    GenerationOptions,
    LLMConfigurationError,
    LLMMessage,
    LLMProviderError,
    ModelInfo,
    ProviderHealth,
    ProviderState,
)
from llm.provider_manager import (
    ProviderAttempt,
    ProviderManager,
)


class ModelRouterError(RuntimeError):
    """Erro geral ao selecionar ou usar um modelo."""


class NoMatchingModelError(ModelRouterError):
    """Nenhum modelo disponível atende aos requisitos."""


class RoutingTask(StrEnum):
    GENERAL = "general"
    CHAT = "chat"
    PLANNING = "planning"
    CODING = "coding"
    DATA_ANALYSIS = "data_analysis"
    RAG = "rag"
    SUMMARIZATION = "summarization"
    EXTRACTION = "extraction"
    REASONING = "reasoning"


@dataclass(frozen=True, slots=True)
class ModelPreference:
    provider: str
    model: str
    priority: int = 100
    capabilities: frozenset[str] = frozenset(
        {
            "chat",
        }
    )
    context_window: int | None = None
    tasks: frozenset[RoutingTask] = frozenset(
        {
            RoutingTask.GENERAL,
        }
    )
    enabled: bool = True
    local: bool = True
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        provider = str(
            self.provider
        ).strip()
        model = str(
            self.model
        ).strip()

        if not provider:
            raise LLMConfigurationError(
                "provider não pode estar vazio."
            )

        if not model:
            raise LLMConfigurationError(
                "model não pode estar vazio."
            )

        if self.priority < 0:
            raise LLMConfigurationError(
                "priority não pode ser negativa."
            )

        if (
            self.context_window is not None
            and self.context_window < 1
        ):
            raise LLMConfigurationError(
                "context_window deve ser maior ou igual a 1."
            )

        capabilities = frozenset(
            str(item).strip()
            for item in self.capabilities
            if str(item).strip()
        )

        tasks = frozenset(
            RoutingTask(
                task
            )
            for task in self.tasks
        )

        metadata = dict(
            self.metadata
        )

        object.__setattr__(
            self,
            "provider",
            provider,
        )
        object.__setattr__(
            self,
            "model",
            model,
        )
        object.__setattr__(
            self,
            "capabilities",
            capabilities,
        )
        object.__setattr__(
            self,
            "tasks",
            tasks,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )


@dataclass(frozen=True, slots=True)
class ModelRouteRequest:
    task: RoutingTask = RoutingTask.GENERAL
    preferred_provider: str | None = None
    preferred_model: str | None = None
    required_capabilities: frozenset[str] = frozenset(
        {
            "chat",
        }
    )
    minimum_context_window: int | None = None
    local_only: bool = False
    allow_degraded: bool = True
    force_health_check: bool = False

    def __post_init__(self) -> None:
        try:
            task = RoutingTask(
                self.task
            )

        except ValueError as exc:
            raise LLMConfigurationError(
                "Tipo de tarefa inválido."
            ) from exc

        preferred_provider = (
            str(
                self.preferred_provider
            ).strip()
            if self.preferred_provider is not None
            else None
        )
        preferred_model = (
            str(
                self.preferred_model
            ).strip()
            if self.preferred_model is not None
            else None
        )

        if preferred_provider == "":
            preferred_provider = None

        if preferred_model == "":
            preferred_model = None

        capabilities = frozenset(
            str(item).strip()
            for item in self.required_capabilities
            if str(item).strip()
        )

        if (
            self.minimum_context_window is not None
            and self.minimum_context_window < 1
        ):
            raise LLMConfigurationError(
                "minimum_context_window deve ser maior ou igual a 1."
            )

        object.__setattr__(
            self,
            "task",
            task,
        )
        object.__setattr__(
            self,
            "preferred_provider",
            preferred_provider,
        )
        object.__setattr__(
            self,
            "preferred_model",
            preferred_model,
        )
        object.__setattr__(
            self,
            "required_capabilities",
            capabilities,
        )


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    provider: str
    model: str
    score: int
    health_state: ProviderState
    capabilities: frozenset[str]
    context_window: int | None
    local: bool
    reasons: tuple[str, ...]

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "score": self.score,
            "health_state": self.health_state.value,
            "capabilities": sorted(
                self.capabilities
            ),
            "context_window": self.context_window,
            "local": self.local,
            "reasons": list(
                self.reasons
            ),
        }


@dataclass(frozen=True, slots=True)
class ModelRoute:
    request: ModelRouteRequest
    selected: ModelCandidate
    candidates: tuple[ModelCandidate, ...]

    def format_report(
        self,
    ) -> str:
        lines = [
            f"Tarefa: {self.request.task.value}",
            (
                f"Selecionado: {self.selected.provider}/"
                f"{self.selected.model}"
            ),
            "Candidatos:",
        ]

        for candidate in self.candidates:
            lines.append(
                f"- {candidate.provider}/{candidate.model}: "
                f"score={candidate.score}; "
                f"estado={candidate.health_state.value}; "
                + "; ".join(
                    candidate.reasons
                )
            )

        return "\n".join(
            lines
        )


@dataclass(frozen=True, slots=True)
class RoutedChatResponse:
    response: ChatResponse
    route: ModelRoute
    attempts: tuple[ProviderAttempt, ...]
    fallback_used: bool

    def to_dict(
        self,
        *,
        include_raw: bool = False,
    ) -> dict[str, Any]:
        return {
            "response": self.response.to_dict(
                include_raw=include_raw
            ),
            "route": {
                "selected": self.route.selected.to_dict(),
                "candidates": [
                    item.to_dict()
                    for item in self.route.candidates
                ],
                "task": self.route.request.task.value,
            },
            "attempts": [
                attempt.to_dict()
                for attempt in self.attempts
            ],
            "fallback_used": self.fallback_used,
        }


class ModelRouter:
    """
    Seleciona modelos deterministicamente por tarefa, capacidade,
    contexto, preferência e saúde do provedor.

    O roteador pode usar preferências explícitas ou descobrir modelos
    anunciados pelos provedores. Cada tentativa mantém seu próprio modelo,
    evitando enviar o identificador de um provedor para outro durante fallback.
    """

    _TASK_CAPABILITIES: dict[
        RoutingTask,
        frozenset[str],
    ] = {
        RoutingTask.GENERAL: frozenset(
            {
                "chat",
            }
        ),
        RoutingTask.CHAT: frozenset(
            {
                "chat",
            }
        ),
        RoutingTask.PLANNING: frozenset(
            {
                "chat",
                "reasoning",
            }
        ),
        RoutingTask.CODING: frozenset(
            {
                "chat",
                "code",
            }
        ),
        RoutingTask.DATA_ANALYSIS: frozenset(
            {
                "chat",
                "reasoning",
            }
        ),
        RoutingTask.RAG: frozenset(
            {
                "chat",
            }
        ),
        RoutingTask.SUMMARIZATION: frozenset(
            {
                "chat",
            }
        ),
        RoutingTask.EXTRACTION: frozenset(
            {
                "chat",
            }
        ),
        RoutingTask.REASONING: frozenset(
            {
                "chat",
                "reasoning",
            }
        ),
    }

    def __init__(
        self,
        provider_manager: ProviderManager,
        preferences: Iterable[ModelPreference] = (),
    ) -> None:
        if not isinstance(
            provider_manager,
            ProviderManager,
        ):
            raise LLMConfigurationError(
                "provider_manager deve ser uma instância de ProviderManager."
            )

        self.provider_manager = provider_manager
        self._preferences: list[
            ModelPreference
        ] = []

        for preference in preferences:
            self.register_preference(
                preference
            )

    def register_preference(
        self,
        preference: ModelPreference,
        *,
        replace_existing: bool = False,
    ) -> None:
        if not isinstance(
            preference,
            ModelPreference,
        ):
            raise LLMConfigurationError(
                "preference deve ser uma instância de ModelPreference."
            )

        for index, current in enumerate(
            self._preferences
        ):
            if (
                current.provider == preference.provider
                and current.model == preference.model
            ):
                if not replace_existing:
                    raise LLMConfigurationError(
                        "A preferência deste provedor/modelo já existe."
                    )

                self._preferences[
                    index
                ] = preference
                return

        self._preferences.append(
            preference
        )

    def preferences(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[ModelPreference, ...]:
        preferences = [
            item
            for item in self._preferences
            if item.enabled or not enabled_only
        ]
        preferences.sort(
            key=lambda item: (
                item.priority,
                item.provider,
                item.model,
            )
        )

        return tuple(
            preferences
        )

    def _required_capabilities(
        self,
        route_request: ModelRouteRequest,
    ) -> frozenset[str]:
        return frozenset(
            set(
                self._TASK_CAPABILITIES[
                    route_request.task
                ]
            )
            | set(
                route_request.required_capabilities
            )
        )

    @staticmethod
    def _health_accepted(
        health: ProviderHealth,
        *,
        allow_degraded: bool,
    ) -> bool:
        if health.state == ProviderState.ONLINE:
            return True

        return (
            allow_degraded
            and health.state == ProviderState.DEGRADED
        )

    def _model_preferences_for_provider(
        self,
        provider_name: str,
    ) -> tuple[ModelPreference, ...]:
        return tuple(
            preference
            for preference in self.preferences()
            if preference.provider == provider_name
        )

    def _discover_provider_models(
        self,
        provider_name: str,
    ) -> tuple[ModelPreference, ...]:
        provider = self.provider_manager.get(
            provider_name
        )
        configured = self._model_preferences_for_provider(
            provider_name
        )

        if configured:
            return configured

        try:
            models = provider.list_models()

        except LLMProviderError:
            models = ()

        if not models:
            return (
                ModelPreference(
                    provider=provider_name,
                    model=provider.default_model,
                    priority=100,
                    capabilities=frozenset(
                        {
                            "chat",
                        }
                    ),
                    tasks=frozenset(
                        {
                            RoutingTask.GENERAL,
                        }
                    ),
                    local=True,
                    metadata={
                        "discovered": False,
                        "default_model": True,
                    },
                ),
            )

        return tuple(
            self._preference_from_model_info(
                model
            )
            for model in models
        )

    @staticmethod
    def _preference_from_model_info(
        model: ModelInfo,
    ) -> ModelPreference:
        capabilities = set(
            model.capabilities
        )

        # ModelInfo de servidores OpenAI-compatible pode anunciar apenas chat.
        # O roteamento especializado deve ser declarado por preferências
        # explícitas quando o servidor não fornece essas capacidades.
        return ModelPreference(
            provider=model.provider,
            model=model.model_id,
            priority=100,
            capabilities=frozenset(
                capabilities
            ),
            context_window=model.context_window,
            tasks=frozenset(
                {
                    RoutingTask.GENERAL,
                    RoutingTask.CHAT,
                    RoutingTask.SUMMARIZATION,
                    RoutingTask.EXTRACTION,
                    RoutingTask.RAG,
                }
            ),
            local=True,
            metadata={
                "discovered": True,
                **model.metadata,
            },
        )

    def _score(
        self,
        preference: ModelPreference,
        route_request: ModelRouteRequest,
        health: ProviderHealth,
        required_capabilities: frozenset[str],
    ) -> ModelCandidate | None:
        if not preference.enabled:
            return None

        if (
            route_request.local_only
            and not preference.local
        ):
            return None

        if not required_capabilities.issubset(
            preference.capabilities
        ):
            return None

        if (
            route_request.minimum_context_window is not None
            and (
                preference.context_window is None
                or preference.context_window
                < route_request.minimum_context_window
            )
        ):
            return None

        if not self._health_accepted(
            health,
            allow_degraded=route_request.allow_degraded,
        ):
            return None

        score = 1_000
        reasons: list[str] = [
            "atende às capacidades obrigatórias",
        ]

        if (
            route_request.task in preference.tasks
            or RoutingTask.GENERAL in preference.tasks
        ):
            score += 250
            reasons.append(
                "é indicado para o tipo de tarefa"
            )
        else:
            score -= 100
            reasons.append(
                "não possui preferência específica para a tarefa"
            )

        if (
            route_request.preferred_provider is not None
            and preference.provider
            == route_request.preferred_provider
        ):
            score += 600
            reasons.append(
                "provedor preferido"
            )

        if (
            route_request.preferred_model is not None
            and preference.model
            == route_request.preferred_model
        ):
            score += 800
            reasons.append(
                "modelo preferido"
            )

        if health.state == ProviderState.ONLINE:
            score += 200
            reasons.append(
                "provedor online"
            )
        elif health.state == ProviderState.DEGRADED:
            score += 50
            reasons.append(
                "provedor degradado, mas utilizável"
            )

        if preference.local:
            score += 50
            reasons.append(
                "modelo local"
            )

        if preference.context_window is not None:
            score += min(
                100,
                preference.context_window // 4096,
            )
            reasons.append(
                f"contexto={preference.context_window}"
            )

        score += max(
            0,
            200 - preference.priority,
        )
        reasons.append(
            f"prioridade={preference.priority}"
        )

        return ModelCandidate(
            provider=preference.provider,
            model=preference.model,
            score=score,
            health_state=health.state,
            capabilities=preference.capabilities,
            context_window=preference.context_window,
            local=preference.local,
            reasons=tuple(
                reasons
            ),
        )

    def rank(
        self,
        route_request: ModelRouteRequest,
    ) -> tuple[ModelCandidate, ...]:
        if not isinstance(
            route_request,
            ModelRouteRequest,
        ):
            raise LLMConfigurationError(
                "route_request deve ser uma instância de ModelRouteRequest."
            )

        required_capabilities = self._required_capabilities(
            route_request
        )
        candidates: list[
            ModelCandidate
        ] = []

        for provider_name in self.provider_manager.names():
            health = self.provider_manager.health_check(
                provider_name,
                force=route_request.force_health_check,
            )

            for preference in self._discover_provider_models(
                provider_name
            ):
                candidate = self._score(
                    preference,
                    route_request,
                    health,
                    required_capabilities,
                )

                if candidate is not None:
                    candidates.append(
                        candidate
                    )

        candidates.sort(
            key=lambda item: (
                -item.score,
                item.provider,
                item.model,
            )
        )

        return tuple(
            candidates
        )

    def route(
        self,
        route_request: ModelRouteRequest,
    ) -> ModelRoute:
        candidates = self.rank(
            route_request
        )

        if not candidates:
            required = ", ".join(
                sorted(
                    self._required_capabilities(
                        route_request
                    )
                )
            )

            raise NoMatchingModelError(
                "Nenhum modelo disponível atende aos requisitos: "
                f"tarefa={route_request.task.value}; "
                f"capacidades={required}."
            )

        return ModelRoute(
            request=route_request,
            selected=candidates[
                0
            ],
            candidates=candidates,
        )

    def generate(
        self,
        chat_request: ChatRequest,
        *,
        route_request: ModelRouteRequest | None = None,
        fallback: bool = True,
    ) -> RoutedChatResponse:
        if not isinstance(
            chat_request,
            ChatRequest,
        ):
            raise LLMConfigurationError(
                "chat_request deve ser uma instância de ChatRequest."
            )

        route = self.route(
            route_request
            if route_request is not None
            else ModelRouteRequest()
        )
        attempts: list[
            ProviderAttempt
        ] = []
        last_error: Exception | None = None

        candidates = (
            route.candidates
            if fallback
            else (
                route.selected,
            )
        )

        for candidate in candidates:
            provider = self.provider_manager.get(
                candidate.provider
            )
            request_for_candidate = replace(
                chat_request,
                model=candidate.model,
            )

            try:
                response = provider.generate(
                    request_for_candidate
                )

            except LLMProviderError as exc:
                last_error = exc
                attempts.append(
                    ProviderAttempt(
                        provider=candidate.provider,
                        success=False,
                        error=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                        health_state=candidate.health_state,
                        model=candidate.model,
                    )
                )
                self.provider_manager.health_checker.clear_cache(
                    candidate.provider
                )
                continue

            except Exception as exc:
                last_error = exc
                attempts.append(
                    ProviderAttempt(
                        provider=candidate.provider,
                        success=False,
                        error=(
                            f"{type(exc).__name__}: {exc}"
                        ),
                        health_state=candidate.health_state,
                        model=candidate.model,
                    )
                )
                self.provider_manager.health_checker.clear_cache(
                    candidate.provider
                )
                continue

            attempts.append(
                ProviderAttempt(
                    provider=candidate.provider,
                    success=True,
                    health_state=candidate.health_state,
                    model=response.model,
                )
            )

            selected_route = ModelRoute(
                request=route.request,
                selected=candidate,
                candidates=route.candidates,
            )

            return RoutedChatResponse(
                response=response,
                route=selected_route,
                attempts=tuple(
                    attempts
                ),
                fallback_used=len(
                    attempts
                ) > 1,
            )

        details = "; ".join(
            (
                f"{attempt.provider}/{attempt.model}: "
                f"{attempt.error or 'falha desconhecida'}"
            )
            for attempt in attempts
        )

        raise NoMatchingModelError(
            "Todos os modelos candidatos falharam. "
            f"Tentativas: {details}"
        ) from last_error

    def chat_response(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        *,
        task: RoutingTask = RoutingTask.GENERAL,
        preferred_provider: str | None = None,
        preferred_model: str | None = None,
        required_capabilities: Iterable[str] = (),
        minimum_context_window: int | None = None,
        local_only: bool = False,
        allow_degraded: bool = True,
        force_health_check: bool = False,
        options: GenerationOptions | None = None,
        fallback: bool = True,
    ) -> RoutedChatResponse:
        request = ChatRequest.from_messages(
            messages,
            options=options,
        )
        route_request = ModelRouteRequest(
            task=task,
            preferred_provider=preferred_provider,
            preferred_model=preferred_model,
            required_capabilities=frozenset(
                required_capabilities
            ),
            minimum_context_window=minimum_context_window,
            local_only=local_only,
            allow_degraded=allow_degraded,
            force_health_check=force_health_check,
        )

        return self.generate(
            request,
            route_request=route_request,
            fallback=fallback,
        )

    def chat(
        self,
        messages: Sequence[
            LLMMessage | Mapping[str, Any] | object
        ],
        **kwargs: Any,
    ) -> str:
        return self.chat_response(
            messages,
            **kwargs,
        ).response.content