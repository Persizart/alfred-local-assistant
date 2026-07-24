from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from core.agent_selection import (
    AgentDescriptor,
    AgentRegistry,
    build_default_agent_registry,
)
from core.permission_manager import (
    PermissionManager,
    PermissionPolicy,
)
from core.planning import (
    ChatProvider,
    RiskLevel,
    TaskPlan,
    TaskPlanner,
)
from core.recovery import (
    BatchRecoveryReport,
    RecoveryPolicy,
    RecoveryReport,
    TaskRecoveryManager,
)
from core.task_executor import (
    BatchExecutionOutcome,
    ExecutionOutcome,
    TaskExecutor,
)
from core.task_state import TaskState
from core.task_store import (
    SQLiteTaskStore,
    TaskSummary,
)
from core.tool_manager import (
    ArgumentValidator,
    ToolDescriptor,
    ToolManager,
    ToolRegistry,
)


class CoreRuntimeError(RuntimeError):
    """Erro geral do ambiente integrado do Core."""


class CoreRuntimeConfigurationError(CoreRuntimeError):
    """A configuração do ambiente integrado é inválida."""


@dataclass(frozen=True, slots=True)
class CoreRuntimeConfig:
    database_path: Path = Path(
        "data"
    ) / "tasks.db"
    online_available: bool = True
    planner_max_steps: int = 12
    checkpoint_before_execution: bool = True
    checkpoint_after_execution: bool = True
    recover_on_start: bool = False
    recovery_limit: int = 100

    def __post_init__(self) -> None:
        database_path = Path(
            self.database_path
        ).expanduser()

        if not str(
            database_path
        ).strip():
            raise CoreRuntimeConfigurationError(
                "database_path não pode estar vazio."
            )

        if self.planner_max_steps < 1:
            raise CoreRuntimeConfigurationError(
                "planner_max_steps deve ser maior ou igual a 1."
            )

        if self.recovery_limit < 1:
            raise CoreRuntimeConfigurationError(
                "recovery_limit deve ser maior ou igual a 1."
            )

        if self.recovery_limit > 1000:
            raise CoreRuntimeConfigurationError(
                "recovery_limit não pode ultrapassar 1000."
            )

        object.__setattr__(
            self,
            "database_path",
            database_path,
        )


class CoreRuntime:
    """
    Ponto central de composição do Core do Alfred.

    O runtime reúne:
    - registro e seleção declarativa de agentes;
    - registro e execução controlada de ferramentas;
    - política central de permissões;
    - planejamento multi-etapas;
    - persistência SQLite;
    - execução, pausa, retomada e cancelamento;
    - recuperação após interrupções.

    O runtime não registra automaticamente ferramentas do Windows, Python,
    arquivos ou agentes concretos. O orquestrador fará essa ligação uma única
    vez na etapa final de integração.
    """

    def __init__(
        self,
        *,
        config: CoreRuntimeConfig | None = None,
        chat_provider: ChatProvider | None = None,
        agent_registry: AgentRegistry | None = None,
        tool_registry: ToolRegistry | None = None,
        permission_manager: PermissionManager | None = None,
        task_store: SQLiteTaskStore | None = None,
        recovery_policy: RecoveryPolicy | None = None,
    ) -> None:
        self.config = (
            config
            if config is not None
            else CoreRuntimeConfig()
        )

        self.chat_provider = chat_provider
        self.agent_registry = (
            agent_registry
            if agent_registry is not None
            else build_default_agent_registry()
        )
        self.tool_registry = (
            tool_registry
            if tool_registry is not None
            else ToolRegistry()
        )
        self.tool_manager = ToolManager(
            self.tool_registry
        )
        self.permission_manager = (
            permission_manager
            if permission_manager is not None
            else PermissionManager(
                PermissionPolicy()
            )
        )
        self.task_store = (
            task_store
            if task_store is not None
            else SQLiteTaskStore(
                self.config.database_path
            )
        )

        self._owns_task_store = (
            task_store is None
        )
        self._closed = False
        self.planner: TaskPlanner | None = None
        self.last_recovery_report: (
            BatchRecoveryReport | None
        ) = None

        self._register_builtin_tools()

        self.executor = TaskExecutor(
            store=self.task_store,
            tool_manager=self.tool_manager,
            permission_manager=self.permission_manager,
            agent_registry=self.agent_registry,
            online_available=self.config.online_available,
            checkpoint_before_execution=(
                self.config.checkpoint_before_execution
            ),
            checkpoint_after_execution=(
                self.config.checkpoint_after_execution
            ),
        )
        self.recovery_manager = TaskRecoveryManager(
            self.task_store,
            policy=recovery_policy,
        )

        if self.chat_provider is not None:
            self.configure_planner(
                self.chat_provider
            )

        if self.config.recover_on_start:
            self.last_recovery_report = (
                self.recovery_manager.recover_all(
                    limit=self.config.recovery_limit
                )
            )

    def _ensure_open(
        self,
    ) -> None:
        if self._closed:
            raise CoreRuntimeError(
                "O CoreRuntime está fechado."
            )

    @staticmethod
    def _request_clarification(
        question: str,
    ) -> str:
        question = str(
            question
        ).strip()

        if not question:
            raise ValueError(
                "A pergunta de esclarecimento não pode estar vazia."
            )

        return question

    def _register_builtin_tools(
        self,
    ) -> None:
        existing_names = set(
            self.tool_registry.names(
                enabled_only=False
            )
        )

        if "request_clarification" not in existing_names:
            self.tool_registry.register_handler(
                name="request_clarification",
                description=(
                    "Solicita ao usuário uma informação necessária "
                    "antes de continuar o plano."
                ),
                handler=self._request_clarification,
                risk_level=RiskLevel.LOW,
                allowed_agents={
                    "core",
                },
                tags={
                    "core",
                    "clarification",
                },
            )

    def _agent_can_use_tool(
        self,
        agent: AgentDescriptor,
        tool: ToolDescriptor,
    ) -> bool:
        if not agent.enabled:
            return False

        if not tool.enabled:
            return False

        if not agent.supports_action(
            tool.name
        ):
            return False

        if not tool.permits_agent(
            agent.name
        ):
            return False

        if (
            not self.executor.online_available
            and (
                agent.requires_online
                or tool.requires_online
            )
        ):
            return False

        return True

    def planning_actions(
        self,
    ) -> frozenset[str]:
        self._ensure_open()
        actions: set[str] = set()

        agents = self.agent_registry.list(
            enabled_only=True
        )

        for tool in self.tool_registry.list(
            enabled_only=True
        ):
            if any(
                self._agent_can_use_tool(
                    agent,
                    tool,
                )
                for agent in agents
            ):
                actions.add(
                    tool.name
                )

        return frozenset(
            actions
        )

    def planning_agents(
        self,
    ) -> frozenset[str]:
        self._ensure_open()
        actions = self.planning_actions()
        names: set[str] = set()

        for agent in self.agent_registry.list(
            enabled_only=True
        ):
            if any(
                action in agent.supported_actions
                and self.tool_registry.get(
                    action
                ).permits_agent(
                    agent.name
                )
                for action in actions
            ):
                names.add(
                    agent.name
                )

        return frozenset(
            names
        )

    def configure_planner(
        self,
        chat_provider: ChatProvider | None = None,
        *,
        max_steps: int | None = None,
    ) -> TaskPlanner:
        self._ensure_open()

        provider = (
            chat_provider
            if chat_provider is not None
            else self.chat_provider
        )

        if provider is None:
            raise CoreRuntimeConfigurationError(
                "Um chat_provider é necessário para configurar "
                "o planejador."
            )

        allowed_actions = set(
            self.planning_actions()
        )
        allowed_agents = set(
            self.planning_agents()
        )

        if not allowed_actions:
            raise CoreRuntimeConfigurationError(
                "Nenhuma ferramenta compatível está registrada "
                "para o planejador."
            )

        if not allowed_agents:
            raise CoreRuntimeConfigurationError(
                "Nenhum agente compatível está disponível "
                "para o planejador."
            )

        planner_max_steps = (
            self.config.planner_max_steps
            if max_steps is None
            else int(
                max_steps
            )
        )

        if planner_max_steps < 1:
            raise CoreRuntimeConfigurationError(
                "max_steps deve ser maior ou igual a 1."
            )

        self.chat_provider = provider
        self.planner = TaskPlanner(
            provider,
            allowed_actions=allowed_actions,
            allowed_agents=allowed_agents,
            max_steps=planner_max_steps,
        )

        return self.planner

    def refresh_planner(
        self,
    ) -> TaskPlanner:
        return self.configure_planner(
            self.chat_provider
        )

    def register_agent(
        self,
        descriptor: AgentDescriptor,
        *,
        replace: bool = False,
        refresh_planner: bool = True,
    ) -> None:
        self._ensure_open()
        self.agent_registry.register(
            descriptor,
            replace=replace,
        )

        if (
            refresh_planner
            and self.chat_provider is not None
        ):
            self.refresh_planner()

    def register_tool_descriptor(
        self,
        descriptor: ToolDescriptor,
        *,
        replace: bool = False,
        refresh_planner: bool = True,
    ) -> ToolDescriptor:
        self._ensure_open()
        self.tool_registry.register(
            descriptor,
            replace=replace,
        )

        if (
            refresh_planner
            and self.chat_provider is not None
        ):
            self.refresh_planner()

        return descriptor

    def register_tool(
        self,
        *,
        name: str,
        description: str,
        handler: Callable[..., Any],
        risk_level: RiskLevel = RiskLevel.LOW,
        requires_confirmation: bool = False,
        allowed_agents: tuple[str, ...] | set[str] = (),
        requires_online: bool = False,
        enabled: bool = True,
        sensitive_parameters: tuple[str, ...] | set[str] = (),
        validator: ArgumentValidator | None = None,
        tags: tuple[str, ...] | set[str] = (),
        metadata: Mapping[str, Any] | None = None,
        replace: bool = False,
        refresh_planner: bool = True,
    ) -> ToolDescriptor:
        self._ensure_open()

        descriptor = self.tool_registry.register_handler(
            name=name,
            description=description,
            handler=handler,
            risk_level=risk_level,
            requires_confirmation=requires_confirmation,
            allowed_agents=allowed_agents,
            requires_online=requires_online,
            enabled=enabled,
            sensitive_parameters=sensitive_parameters,
            validator=validator,
            tags=tags,
            metadata=metadata,
            replace=replace,
        )

        if (
            refresh_planner
            and self.chat_provider is not None
        ):
            self.refresh_planner()

        return descriptor

    def create_plan(
        self,
        user_request: str,
        *,
        context: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskPlan:
        self._ensure_open()

        if self.chat_provider is None:
            raise CoreRuntimeConfigurationError(
                "O runtime não possui um chat_provider."
            )

        current_actions = self.planning_actions()
        current_agents = self.planning_agents()

        if (
            self.planner is None
            or self.planner.allowed_actions
            != set(
                current_actions
            )
            or self.planner.allowed_agents
            != set(
                current_agents
            )
        ):
            self.refresh_planner()

        assert self.planner is not None

        return self.planner.create_plan(
            user_request,
            context=context,
            metadata=(
                dict(
                    metadata
                )
                if metadata is not None
                else None
            ),
        )

    def create_task(
        self,
        plan: TaskPlan,
        *,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExecutionOutcome:
        self._ensure_open()

        return self.executor.create_task(
            plan,
            task_id=task_id,
            metadata=metadata,
        )

    def plan_and_create_task(
        self,
        user_request: str,
        *,
        context: str | None = None,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[TaskPlan, ExecutionOutcome]:
        plan = self.create_plan(
            user_request,
            context=context,
            metadata=metadata,
        )
        outcome = self.create_task(
            plan,
            task_id=task_id,
            metadata=metadata,
        )

        return (
            plan,
            outcome,
        )

    def load_task(
        self,
        task_id: str,
    ) -> TaskState:
        self._ensure_open()
        return self.task_store.load(
            task_id
        )

    def execute_next(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.execute_next(
            task_id
        )

    def run_until_blocked(
        self,
        task_id: str,
        *,
        max_steps: int = 50,
    ) -> BatchExecutionOutcome:
        self._ensure_open()
        return self.executor.run_until_blocked(
            task_id,
            max_steps=max_steps,
        )

    def approve_task(
        self,
        task_id: str,
        *,
        approved_by: str = "user",
        ttl_seconds: int | None = None,
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.approve_pending(
            task_id,
            approved_by=approved_by,
            ttl_seconds=ttl_seconds,
        )

    def deny_task(
        self,
        task_id: str,
        *,
        reason: str = "Ação não autorizada pelo usuário.",
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.deny_pending(
            task_id,
            reason=reason,
        )

    def pause_task(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.pause(
            task_id
        )

    def resume_task(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.resume(
            task_id
        )

    def cancel_task(
        self,
        task_id: str,
        *,
        reason: str = "Tarefa cancelada pelo usuário.",
    ) -> ExecutionOutcome:
        self._ensure_open()
        return self.executor.cancel(
            task_id,
            reason=reason,
        )

    def recover_task(
        self,
        task_id: str,
    ) -> RecoveryReport:
        self._ensure_open()
        return self.recovery_manager.recover_task(
            task_id
        )

    def recover_all(
        self,
        *,
        limit: int | None = None,
    ) -> BatchRecoveryReport:
        self._ensure_open()
        return self.recovery_manager.recover_all(
            limit=limit
        )

    def list_tasks(
        self,
        *,
        statuses: tuple[str, ...] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[TaskSummary, ...]:
        self._ensure_open()
        return self.task_store.list_tasks(
            statuses=statuses,
            limit=limit,
            offset=offset,
        )

    def set_online_available(
        self,
        available: bool,
    ) -> None:
        self._ensure_open()
        self.executor.online_available = bool(
            available
        )

        if self.chat_provider is not None:
            self.refresh_planner()

    def status_report(
        self,
    ) -> str:
        self._ensure_open()

        planner_state = (
            "configurado"
            if self.planner is not None
            else "não configurado"
        )
        online_state = (
            "online"
            if self.executor.online_available
            else "offline"
        )

        return (
            "Core Runtime do Alfred\n"
            f"Modo: {online_state}\n"
            f"Planejador: {planner_state}\n"
            f"Agentes disponíveis: "
            f"{len(self.agent_registry.list())}\n"
            f"Ferramentas registradas: "
            f"{len(self.tool_registry.list())}\n"
            f"Ações planejáveis: "
            f"{len(self.planning_actions())}\n"
            f"Tarefas persistidas: "
            f"{self.task_store.count()}\n"
            f"Banco: {self.task_store.database_path}"
        )

    def close(
        self,
    ) -> None:
        if self._closed:
            return

        if self._owns_task_store:
            self.task_store.close()

        self._closed = True

    def __enter__(
        self,
    ) -> CoreRuntime:
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        self.close()