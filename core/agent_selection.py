from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable


class AgentSelectionError(RuntimeError):
    """Erro ao registrar, localizar ou selecionar um agente."""


@dataclass(frozen=True, slots=True)
class AgentDescriptor:
    name: str
    description: str
    capabilities: frozenset[str]
    supported_actions: frozenset[str]
    priority: int = 100
    enabled: bool = True
    requires_online: bool = False
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        name = self.name.strip()

        if not name:
            raise AgentSelectionError(
                "O nome do agente não pode estar vazio."
            )

        description = self.description.strip()

        if not description:
            raise AgentSelectionError(
                f"O agente '{name}' precisa de uma descrição."
            )

        capabilities = frozenset(
            item.strip()
            for item in self.capabilities
            if item.strip()
        )

        supported_actions = frozenset(
            item.strip()
            for item in self.supported_actions
            if item.strip()
        )

        if not capabilities:
            raise AgentSelectionError(
                f"O agente '{name}' precisa de pelo menos uma capacidade."
            )

        if not supported_actions:
            raise AgentSelectionError(
                f"O agente '{name}' precisa de pelo menos uma ação."
            )

        if self.priority < 0:
            raise AgentSelectionError(
                "A prioridade do agente não pode ser negativa."
            )

        try:
            metadata = dict(
                self.metadata
            )

        except (TypeError, ValueError) as error:
            raise AgentSelectionError(
                f"Os metadados do agente '{name}' são inválidos."
            ) from error

        object.__setattr__(
            self,
            "name",
            name,
        )
        object.__setattr__(
            self,
            "description",
            description,
        )
        object.__setattr__(
            self,
            "capabilities",
            capabilities,
        )
        object.__setattr__(
            self,
            "supported_actions",
            supported_actions,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    def supports_action(
        self,
        action: str,
    ) -> bool:
        return action.strip() in self.supported_actions

    def has_capabilities(
        self,
        required: Iterable[str],
    ) -> bool:
        required_set = {
            item.strip()
            for item in required
            if item.strip()
        }

        return required_set.issubset(
            self.capabilities
        )


@dataclass(frozen=True, slots=True)
class AgentSelectionRequest:
    action: str
    task_text: str = ""
    required_capabilities: frozenset[str] = frozenset()
    preferred_agent: str | None = None
    online_available: bool = True
    max_candidates: int = 5

    def __post_init__(self) -> None:
        action = self.action.strip()

        if not action:
            raise AgentSelectionError(
                "A ação da seleção não pode estar vazia."
            )

        task_text = self.task_text.strip()

        required_capabilities = frozenset(
            item.strip()
            for item in self.required_capabilities
            if item.strip()
        )

        preferred_agent = (
            self.preferred_agent.strip()
            if self.preferred_agent is not None
            else None
        )

        if preferred_agent == "":
            preferred_agent = None

        if self.max_candidates < 1:
            raise AgentSelectionError(
                "max_candidates deve ser maior ou igual a 1."
            )

        object.__setattr__(
            self,
            "action",
            action,
        )
        object.__setattr__(
            self,
            "task_text",
            task_text,
        )
        object.__setattr__(
            self,
            "required_capabilities",
            required_capabilities,
        )
        object.__setattr__(
            self,
            "preferred_agent",
            preferred_agent,
        )


@dataclass(frozen=True, slots=True)
class AgentCandidate:
    agent: AgentDescriptor
    score: int
    reasons: tuple[str, ...]

    def format_report(self) -> str:
        reasons_text = (
            "; ".join(
                self.reasons
            )
            if self.reasons
            else "sem justificativa"
        )

        return (
            f"{self.agent.name}: score={self.score}; "
            f"{reasons_text}"
        )


@dataclass(frozen=True, slots=True)
class AgentSelectionResult:
    request: AgentSelectionRequest
    selected: AgentDescriptor
    candidates: tuple[AgentCandidate, ...]

    def format_report(self) -> str:
        candidates_text = "\n".join(
            f"- {candidate.format_report()}"
            for candidate in self.candidates
        )

        return (
            f"Ação: {self.request.action}\n"
            f"Agente selecionado: {self.selected.name}\n"
            f"Descrição: {self.selected.description}\n\n"
            f"Candidatos:\n{candidates_text}"
        )


class AgentRegistry:
    """
    Registro central das capacidades dos agentes.

    O registro armazena metadados e não instancia agentes concretos.
    Assim, seleção e ciclo de vida permanecem desacoplados.
    """

    def __init__(
        self,
        agents: Iterable[AgentDescriptor] | None = None,
    ) -> None:
        self._agents: dict[
            str,
            AgentDescriptor,
        ] = {}

        if agents is not None:
            for agent in agents:
                self.register(
                    agent
                )

    def register(
        self,
        descriptor: AgentDescriptor,
        *,
        replace: bool = False,
    ) -> None:
        name = descriptor.name

        if (
            name in self._agents
            and not replace
        ):
            raise AgentSelectionError(
                f"O agente '{name}' já está registrado."
            )

        self._agents[
            name
        ] = descriptor

    def unregister(
        self,
        name: str,
    ) -> AgentDescriptor:
        name = name.strip()

        try:
            return self._agents.pop(
                name
            )

        except KeyError as error:
            raise AgentSelectionError(
                f"O agente '{name}' não está registrado."
            ) from error

    def get(
        self,
        name: str,
    ) -> AgentDescriptor:
        name = name.strip()

        try:
            return self._agents[
                name
            ]

        except KeyError as error:
            raise AgentSelectionError(
                f"O agente '{name}' não está registrado."
            ) from error

    def names(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[str, ...]:
        return tuple(
            descriptor.name
            for descriptor in self.list(
                enabled_only=enabled_only
            )
        )

    def list(
        self,
        *,
        enabled_only: bool = True,
    ) -> tuple[AgentDescriptor, ...]:
        descriptors = [
            descriptor
            for descriptor in self._agents.values()
            if (
                descriptor.enabled
                or not enabled_only
            )
        ]

        descriptors.sort(
            key=lambda descriptor: (
                descriptor.priority,
                descriptor.name,
            )
        )

        return tuple(
            descriptors
        )

    def for_action(
        self,
        action: str,
        *,
        enabled_only: bool = True,
    ) -> tuple[AgentDescriptor, ...]:
        action = action.strip()

        if not action:
            raise AgentSelectionError(
                "A ação não pode estar vazia."
            )

        return tuple(
            descriptor
            for descriptor in self.list(
                enabled_only=enabled_only
            )
            if descriptor.supports_action(
                action
            )
        )


class AgentSelector:
    """
    Seleciona agentes deterministicamente por ação, capacidades e prioridade.

    O seletor não usa LLM, não executa ferramentas e não modifica o registro.
    """

    def __init__(
        self,
        registry: AgentRegistry,
    ) -> None:
        self.registry = registry

    @staticmethod
    def _score_candidate(
        descriptor: AgentDescriptor,
        request: AgentSelectionRequest,
    ) -> AgentCandidate | None:
        if not descriptor.enabled:
            return None

        if (
            descriptor.requires_online
            and not request.online_available
        ):
            return None

        if not descriptor.supports_action(
            request.action
        ):
            return None

        if not descriptor.has_capabilities(
            request.required_capabilities
        ):
            return None

        score = 1_000
        reasons: list[str] = [
            "suporta a ação solicitada",
        ]

        if request.required_capabilities:
            capability_bonus = (
                100
                * len(
                    request.required_capabilities
                )
            )

            score += capability_bonus
            reasons.append(
                "possui todas as capacidades obrigatórias"
            )

        if (
            request.preferred_agent is not None
            and descriptor.name
            == request.preferred_agent
        ):
            score += 500
            reasons.append(
                "foi indicado como agente preferido"
            )

        if descriptor.requires_online:
            reasons.append(
                "requer internet e o modo online está disponível"
            )
        else:
            score += 25
            reasons.append(
                "pode operar sem depender da internet"
            )

        priority_bonus = max(
            0,
            200 - descriptor.priority,
        )

        score += priority_bonus
        reasons.append(
            f"prioridade configurada={descriptor.priority}"
        )

        return AgentCandidate(
            agent=descriptor,
            score=score,
            reasons=tuple(reasons),
        )

    def rank(
        self,
        request: AgentSelectionRequest,
    ) -> tuple[AgentCandidate, ...]:
        candidates: list[
            AgentCandidate
        ] = []

        for descriptor in self.registry.list(
            enabled_only=True
        ):
            candidate = self._score_candidate(
                descriptor,
                request,
            )

            if candidate is not None:
                candidates.append(
                    candidate
                )

        candidates.sort(
            key=lambda candidate: (
                -candidate.score,
                candidate.agent.priority,
                candidate.agent.name,
            )
        )

        return tuple(
            candidates[
                : request.max_candidates
            ]
        )

    def select(
        self,
        request: AgentSelectionRequest,
    ) -> AgentSelectionResult:
        candidates = self.rank(
            request
        )

        if not candidates:
            capability_text = (
                ", ".join(
                    sorted(
                        request.required_capabilities
                    )
                )
                if request.required_capabilities
                else "(nenhuma)"
            )

            raise AgentSelectionError(
                "Nenhum agente disponível atende à ação "
                f"'{request.action}' com as capacidades "
                f"{capability_text}."
            )

        return AgentSelectionResult(
            request=request,
            selected=candidates[0].agent,
            candidates=candidates,
        )


def build_default_agent_registry() -> AgentRegistry:
    """
    Cria o registro inicial do Alfred.

    Os nomes e ações são estáveis para uso pelo planejador e orquestrador.
    """

    return AgentRegistry(
        [
            AgentDescriptor(
                name="coding",
                description=(
                    "Analisa, gera e revisa propostas de código "
                    "sem gravar ou executar automaticamente."
                ),
                capabilities=frozenset(
                    {
                        "code_analysis",
                        "code_generation",
                        "code_revision",
                        "syntax_validation",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "analyze_code_file",
                        "generate_code_file",
                        "revise_code_file",
                    }
                ),
                priority=10,
            ),
            AgentDescriptor(
                name="data",
                description=(
                    "Analisa arquivos tabulares locais em modo somente leitura."
                ),
                capabilities=frozenset(
                    {
                        "data_analysis",
                        "tabular_summary",
                        "missing_values",
                        "numeric_statistics",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "analyze_data_file",
                    }
                ),
                priority=20,
            ),
            AgentDescriptor(
                name="file",
                description=(
                    "Lista, lê, pesquisa e consulta metadados de arquivos "
                    "sem alterar o conteúdo."
                ),
                capabilities=frozenset(
                    {
                        "directory_listing",
                        "file_reading",
                        "file_metadata",
                        "text_search",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "list_directory",
                        "read_file",
                        "file_information",
                        "search_text",
                    }
                ),
                priority=20,
            ),
            AgentDescriptor(
                name="security",
                description=(
                    "Coordena análise heurística e Microsoft Defender."
                ),
                capabilities=frozenset(
                    {
                        "heuristic_scan",
                        "defender_scan",
                        "security_report",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "scan_file",
                        "defender_scan",
                        "full_security_scan",
                    }
                ),
                priority=5,
            ),
            AgentDescriptor(
                name="web",
                description=(
                    "Abre sites e pesquisas públicas no navegador padrão."
                ),
                capabilities=frozenset(
                    {
                        "browser_navigation",
                        "public_search",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "open_site",
                        "web_search",
                    }
                ),
                priority=40,
                requires_online=True,
            ),
            AgentDescriptor(
                name="rag",
                description=(
                    "Indexa e consulta a base documental vetorial do Alfred."
                ),
                capabilities=frozenset(
                    {
                        "document_indexing",
                        "semantic_search",
                        "grounded_answer",
                        "source_management",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "rag_status",
                        "rag_index_file",
                        "rag_index_directory",
                        "rag_search",
                        "rag_answer",
                        "rag_list_sources",
                        "rag_remove_source",
                        "rag_clear_index",
                    }
                ),
                priority=15,
            ),
            AgentDescriptor(
                name="core",
                description=(
                    "Executa ações controladas que ainda pertencem "
                    "diretamente ao núcleo do Alfred."
                ),
                capabilities=frozenset(
                    {
                        "application_control",
                        "python_execution",
                        "terminal_execution",
                        "clarification",
                    }
                ),
                supported_actions=frozenset(
                    {
                        "open_application",
                        "check_python_syntax",
                        "run_python_file",
                        "run_python_code",
                        "run_command",
                        "request_clarification",
                    }
                ),
                priority=50,
            ),
        ]
    )