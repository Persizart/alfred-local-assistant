from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Mapping, Protocol

from core.agent_selection import AgentRegistry
from core.permission_manager import (
    PermissionDecision,
    PermissionDeniedError,
    PermissionManager,
    PermissionSubject,
)
from core.planning import (
    PlanStatus,
    PlanStep,
    RiskLevel,
    StepStatus,
    TaskPlan,
)
from core.task_state import (
    TaskEventType,
    TaskState,
)
from core.tool_manager import (
    ToolDescriptor,
    ToolExecutionContext,
    ToolManager,
    ToolPermissionError,
    ToolResult,
)
from core.task_store import (
    TaskConflictError,
    TaskNotFoundError,
)


class TaskExecutorError(RuntimeError):
    """Erro geral da execução de tarefas planejadas."""


class TaskExecutorValidationError(TaskExecutorError):
    """A configuração ou a tarefa recebida é inválida."""


class TaskExecutionBlockedError(TaskExecutorError):
    """A tarefa não pode avançar no estado atual."""


class ExecutionOutcomeType(StrEnum):
    TASK_CREATED = "task_created"
    STEP_EXECUTED = "step_executed"
    WAITING_CONFIRMATION = "waiting_confirmation"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"
    IDLE = "idle"


class TaskStoreProtocol(Protocol):
    def create(
        self,
        state: TaskState,
    ) -> None:
        """Cria uma tarefa."""

    def load(
        self,
        task_id: str,
    ) -> TaskState:
        """Carrega uma tarefa."""

    def save(
        self,
        state: TaskState,
        *,
        expected_revision: int | None = None,
    ) -> None:
        """Salva uma tarefa com controle opcional de revisão."""


@dataclass(frozen=True, slots=True)
class ExecutionOutcome:
    outcome_type: ExecutionOutcomeType
    task_id: str
    plan_status: PlanStatus
    message: str
    step_id: str | None = None
    permission_request_id: str | None = None
    authorization_id: str | None = None
    tool_result: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    @property
    def stopped(
        self,
    ) -> bool:
        return self.outcome_type in {
            ExecutionOutcomeType.WAITING_CONFIRMATION,
            ExecutionOutcomeType.PAUSED,
            ExecutionOutcomeType.COMPLETED,
            ExecutionOutcomeType.FAILED,
            ExecutionOutcomeType.CANCELLED,
            ExecutionOutcomeType.BLOCKED,
            ExecutionOutcomeType.IDLE,
        }

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "outcome_type": self.outcome_type.value,
            "task_id": self.task_id,
            "plan_status": self.plan_status.value,
            "message": self.message,
            "step_id": self.step_id,
            "permission_request_id": self.permission_request_id,
            "authorization_id": self.authorization_id,
            "tool_result": self.tool_result,
            "metadata": dict(
                self.metadata
            ),
        }


@dataclass(frozen=True, slots=True)
class BatchExecutionOutcome:
    task_id: str
    outcomes: tuple[ExecutionOutcome, ...]

    @property
    def final_outcome(
        self,
    ) -> ExecutionOutcome | None:
        if not self.outcomes:
            return None

        return self.outcomes[
            -1
        ]

    def format_report(
        self,
    ) -> str:
        if not self.outcomes:
            return (
                f"Tarefa {self.task_id}: nenhuma etapa executada."
            )

        lines = [
            f"Tarefa: {self.task_id}",
        ]

        for outcome in self.outcomes:
            step_text = (
                f" etapa={outcome.step_id};"
                if outcome.step_id
                else ""
            )

            lines.append(
                f"- {outcome.outcome_type.value};"
                f"{step_text} {outcome.message}"
            )

        return "\n".join(
            lines
        )


class TaskExecutor:
    """
    Executa planos persistidos, uma etapa por vez.

    Fluxo seguro:
    1. carrega e valida o estado persistido;
    2. verifica agente, ferramenta, risco e permissões;
    3. persiste a etapa como RUNNING antes de chamar a ferramenta;
    4. executa a ferramenta;
    5. persiste o resultado final com controle de revisão.

    Se o processo for interrompido durante a ferramenta, o banco mantém a
    etapa como RUNNING para que o RecoveryManager trate a retomada.
    """

    _RISK_ORDER = {
        RiskLevel.LOW: 0,
        RiskLevel.MEDIUM: 1,
        RiskLevel.HIGH: 2,
        RiskLevel.CRITICAL: 3,
    }

    def __init__(
        self,
        *,
        store: TaskStoreProtocol,
        tool_manager: ToolManager,
        permission_manager: PermissionManager,
        agent_registry: AgentRegistry | None = None,
        online_available: bool = True,
        checkpoint_before_execution: bool = True,
        checkpoint_after_execution: bool = True,
    ) -> None:
        self.store = store
        self.tool_manager = tool_manager
        self.permission_manager = permission_manager
        self.agent_registry = agent_registry
        self.online_available = bool(
            online_available
        )
        self.checkpoint_before_execution = bool(
            checkpoint_before_execution
        )
        self.checkpoint_after_execution = bool(
            checkpoint_after_execution
        )

    @staticmethod
    def _clean_task_id(
        task_id: str,
    ) -> str:
        task_id = str(
            task_id
        ).strip()

        if not task_id:
            raise TaskExecutorValidationError(
                "task_id não pode estar vazio."
            )

        return task_id

    @classmethod
    def _maximum_risk(
        cls,
        *levels: RiskLevel,
    ) -> RiskLevel:
        return max(
            (
                RiskLevel(
                    level
                )
                for level in levels
            ),
            key=lambda level: cls._RISK_ORDER[
                level
            ],
        )

    @classmethod
    def _effective_risk(
        cls,
        step: PlanStep,
        descriptor: ToolDescriptor,
    ) -> RiskLevel:
        risk = cls._maximum_risk(
            step.risk_level,
            descriptor.risk_level,
        )

        # PermissionManager.create_request avalia o risco do subject.
        # Uma ferramenta que exige confirmação precisa continuar exigindo
        # confirmação mesmo quando o plano a classificou como LOW.
        if (
            descriptor.requires_confirmation
            and risk == RiskLevel.LOW
        ):
            return RiskLevel.MEDIUM

        return risk

    @staticmethod
    def _result_text(
        result: ToolResult,
    ) -> str:
        if result.output is None:
            return ""

        if isinstance(
            result.output,
            str,
        ):
            return result.output

        try:
            return json.dumps(
                result.to_dict().get(
                    "output"
                ),
                ensure_ascii=False,
                sort_keys=True,
            )

        except (
            TypeError,
            ValueError,
        ):
            return str(
                result.output
            )

    def _validate_agent(
        self,
        step: PlanStep,
    ) -> None:
        if self.agent_registry is None:
            return

        descriptor = self.agent_registry.get(
            step.agent
        )

        if not descriptor.enabled:
            raise TaskExecutionBlockedError(
                f"O agente '{step.agent}' está desativado."
            )

        if not descriptor.supports_action(
            step.action
        ):
            raise TaskExecutionBlockedError(
                f"O agente '{step.agent}' não suporta "
                f"a ação '{step.action}'."
            )

        if (
            descriptor.requires_online
            and not self.online_available
        ):
            raise TaskExecutionBlockedError(
                f"O agente '{step.agent}' exige conexão com a internet."
            )

    def _subject_for_step(
        self,
        state: TaskState,
        step: PlanStep,
        descriptor: ToolDescriptor,
    ) -> PermissionSubject:
        return PermissionSubject(
            action=step.action,
            arguments=step.arguments,
            agent=step.agent,
            risk_level=self._effective_risk(
                step,
                descriptor,
            ),
            plan_id=state.plan.plan_id,
            step_id=step.step_id,
            metadata={
                "task_id": state.task_id,
                "tool_name": descriptor.name,
            },
        )

    def create_task(
        self,
        plan: TaskPlan,
        *,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ExecutionOutcome:
        if not isinstance(
            plan,
            TaskPlan,
        ):
            raise TaskExecutorValidationError(
                "plan deve ser uma instância de TaskPlan."
            )

        state = TaskState.create(
            plan,
            task_id=task_id,
            metadata=metadata,
        )

        self.store.create(
            state
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.TASK_CREATED,
            task_id=state.task_id,
            plan_status=state.plan.status,
            message="Tarefa criada e persistida.",
            metadata={
                "plan_id": state.plan.plan_id,
                "revision": state.revision,
            },
        )

    def load_state(
        self,
        task_id: str,
    ) -> TaskState:
        return self.store.load(
            self._clean_task_id(
                task_id
            )
        )

    def _save(
        self,
        state: TaskState,
        *,
        expected_revision: int,
    ) -> int:
        self.store.save(
            state,
            expected_revision=expected_revision,
        )

        return state.revision

    def _terminal_outcome(
        self,
        state: TaskState,
    ) -> ExecutionOutcome:
        mapping = {
            PlanStatus.COMPLETED: (
                ExecutionOutcomeType.COMPLETED,
                "A tarefa foi concluída.",
            ),
            PlanStatus.FAILED: (
                ExecutionOutcomeType.FAILED,
                state.plan.error
                or "A tarefa falhou.",
            ),
            PlanStatus.CANCELLED: (
                ExecutionOutcomeType.CANCELLED,
                state.plan.error
                or "A tarefa foi cancelada.",
            ),
        }

        outcome_type, message = mapping[
            state.plan.status
        ]

        return ExecutionOutcome(
            outcome_type=outcome_type,
            task_id=state.task_id,
            plan_status=state.plan.status,
            message=message,
        )

    def _prepare_plan(
        self,
        state: TaskState,
    ) -> None:
        if state.plan.status == PlanStatus.DRAFT:
            state.plan.refresh_status()

        if state.plan.status == PlanStatus.READY:
            state.plan.start()
            state.add_event(
                TaskEventType.PLAN_STARTED,
                "Execução do plano iniciada.",
                payload={
                    "plan_id": state.plan.plan_id,
                },
            )

    def _select_next_step(
        self,
        state: TaskState,
    ) -> PlanStep | None:
        running = [
            step
            for step in state.plan.steps
            if step.status == StepStatus.RUNNING
        ]

        if running:
            raise TaskExecutionBlockedError(
                "A tarefa possui uma etapa RUNNING persistida. "
                "Execute a recuperação antes de continuar."
            )

        ready = state.plan.ready_steps()

        if ready:
            return ready[
                0
            ]

        waiting = state.plan.waiting_confirmation_steps()

        if waiting:
            return waiting[
                0
            ]

        state.plan.refresh_status()

        return None

    def _ensure_permission_request(
        self,
        state: TaskState,
        step: PlanStep,
        descriptor: ToolDescriptor,
        subject: PermissionSubject,
        *,
        original_revision: int,
    ) -> ExecutionOutcome:
        if state.pending_permission_request_id is not None:
            return ExecutionOutcome(
                outcome_type=(
                    ExecutionOutcomeType.WAITING_CONFIRMATION
                ),
                task_id=state.task_id,
                plan_status=state.plan.status,
                step_id=step.step_id,
                permission_request_id=(
                    state.pending_permission_request_id
                ),
                message=(
                    "A tarefa já está aguardando confirmação "
                    "do usuário."
                ),
            )

        if step.status != StepStatus.WAITING_CONFIRMATION:
            step.status = StepStatus.WAITING_CONFIRMATION

        request = self.permission_manager.create_request(
            subject,
            reason=(
                f"Executar a ação '{step.action}' com a ferramenta "
                f"'{descriptor.name}'."
            ),
        )

        state.set_pending_permission(
            request.request_id,
            step_id=step.step_id,
        )
        state.add_event(
            TaskEventType.STEP_WAITING_CONFIRMATION,
            "Etapa aguardando confirmação.",
            step_id=step.step_id,
            payload={
                "action": step.action,
                "risk_level": subject.risk_level.value,
                "permission_request_id": request.request_id,
            },
        )

        if self.checkpoint_before_execution:
            state.create_checkpoint(
                reason="aguardando_confirmacao",
                metadata={
                    "step_id": step.step_id,
                },
            )

        self._save(
            state,
            expected_revision=original_revision,
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.WAITING_CONFIRMATION,
            task_id=state.task_id,
            plan_status=state.plan.status,
            step_id=step.step_id,
            permission_request_id=request.request_id,
            message=(
                "A etapa exige confirmação do usuário antes "
                "da execução."
            ),
            metadata={
                "risk_level": subject.risk_level.value,
                "tool_name": descriptor.name,
            },
        )

    def execute_next(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        if state.is_terminal:
            return self._terminal_outcome(
                state
            )

        if state.plan.status == PlanStatus.PAUSED:
            return ExecutionOutcome(
                outcome_type=ExecutionOutcomeType.PAUSED,
                task_id=state.task_id,
                plan_status=state.plan.status,
                message="A tarefa está pausada.",
            )

        self._prepare_plan(
            state
        )

        try:
            step = self._select_next_step(
                state
            )

        except TaskExecutionBlockedError as error:
            return ExecutionOutcome(
                outcome_type=ExecutionOutcomeType.BLOCKED,
                task_id=state.task_id,
                plan_status=state.plan.status,
                message=str(
                    error
                ),
            )

        if step is None:
            if state.is_terminal:
                self._save(
                    state,
                    expected_revision=original_revision,
                )
                return self._terminal_outcome(
                    state
                )

            return ExecutionOutcome(
                outcome_type=ExecutionOutcomeType.IDLE,
                task_id=state.task_id,
                plan_status=state.plan.status,
                message=(
                    "Nenhuma etapa está pronta. Verifique dependências "
                    "ou confirmações pendentes."
                ),
            )

        try:
            self._validate_agent(
                step
            )
            descriptor = self.tool_manager.registry.get(
                step.action
            )

            if descriptor.name != step.action:
                raise TaskExecutionBlockedError(
                    "A ferramenta resolvida não corresponde à ação "
                    "planejada."
                )

            subject = self._subject_for_step(
                state,
                step,
                descriptor,
            )

            evaluation = self.permission_manager.evaluate(
                subject,
                tool_requires_confirmation=(
                    descriptor.requires_confirmation
                    or step.requires_confirmation
                ),
            )

            if evaluation.decision == PermissionDecision.DENY:
                raise PermissionDeniedError(
                    evaluation.reason
                )

        except Exception as error:
            step.status = StepStatus.FAILED
            step.error = (
                f"{type(error).__name__}: {error}"
            )
            step.finished_at = state.updated_at
            state.plan.status = PlanStatus.FAILED
            state.plan.error = step.error
            state.add_event(
                TaskEventType.STEP_FAILED,
                "A etapa foi bloqueada antes da execução.",
                step_id=step.step_id,
                payload={
                    "error": step.error,
                },
            )
            state.create_checkpoint(
                reason="falha_pre_execucao",
                metadata={
                    "step_id": step.step_id,
                },
            )
            self._save(
                state,
                expected_revision=original_revision,
            )

            return ExecutionOutcome(
                outcome_type=ExecutionOutcomeType.FAILED,
                task_id=state.task_id,
                plan_status=state.plan.status,
                step_id=step.step_id,
                message=step.error,
            )

        authorization_id = state.active_authorization_id

        if evaluation.confirmation_required:
            if authorization_id is None:
                return self._ensure_permission_request(
                    state,
                    step,
                    descriptor,
                    subject,
                    original_revision=original_revision,
                )

            try:
                self.permission_manager.validate_authorization(
                    authorization_id,
                    subject,
                )

            except Exception:
                state.active_authorization_id = None

                return self._ensure_permission_request(
                    state,
                    step,
                    descriptor,
                    subject,
                    original_revision=original_revision,
                )

        if step.status == StepStatus.WAITING_CONFIRMATION:
            step.status = StepStatus.READY
            step.requires_confirmation = False

        if step.status == StepStatus.PENDING:
            step.status = StepStatus.READY

        state.plan.start_step(
            step.step_id
        )
        state.add_event(
            TaskEventType.STEP_STARTED,
            "Execução da etapa iniciada.",
            step_id=step.step_id,
            payload={
                "action": step.action,
                "agent": step.agent,
                "arguments": step.arguments,
            },
        )

        confirmation_granted = False

        if authorization_id is not None:
            self.permission_manager.consume_authorization(
                authorization_id,
                subject,
            )
            state.consume_authorization(
                step_id=step.step_id
            )
            confirmation_granted = True

        if self.checkpoint_before_execution:
            state.create_checkpoint(
                reason="antes_da_execucao",
                metadata={
                    "step_id": step.step_id,
                    "action": step.action,
                },
            )

        persisted_running_revision = self._save(
            state,
            expected_revision=original_revision,
        )

        context = ToolExecutionContext(
            agent=step.agent,
            plan_id=state.plan.plan_id,
            step_id=step.step_id,
            user_request=state.plan.user_request,
            online_available=self.online_available,
            confirmation_granted=confirmation_granted,
            authorization_id=authorization_id,
            metadata={
                "task_id": state.task_id,
            },
        )

        try:
            tool_result = self.tool_manager.invoke(
                tool_name=step.action,
                arguments=step.arguments,
                context=context,
            )

        except ToolPermissionError as error:
            tool_result = ToolResult(
                call_id="permission_error",
                tool_name=step.action,
                success=False,
                error=f"{type(error).__name__}: {error}",
            )

        if tool_result.success:
            state.plan.complete_step(
                step.step_id,
                self._result_text(
                    tool_result
                ),
            )
            state.set_last_result(
                tool_result.to_dict()
            )
            state.add_event(
                TaskEventType.STEP_COMPLETED,
                "Etapa concluída com sucesso.",
                step_id=step.step_id,
                payload={
                    "tool_result": tool_result.to_dict(),
                },
            )

            if self.checkpoint_after_execution:
                state.create_checkpoint(
                    reason="apos_execucao",
                    metadata={
                        "step_id": step.step_id,
                        "success": True,
                    },
                )

            state.plan.refresh_status()
            self._save(
                state,
                expected_revision=persisted_running_revision,
            )

            if state.plan.status == PlanStatus.COMPLETED:
                return ExecutionOutcome(
                    outcome_type=ExecutionOutcomeType.COMPLETED,
                    task_id=state.task_id,
                    plan_status=state.plan.status,
                    step_id=step.step_id,
                    message=(
                        "A última etapa foi concluída e a tarefa terminou."
                    ),
                    tool_result=tool_result.to_dict(),
                )

            return ExecutionOutcome(
                outcome_type=ExecutionOutcomeType.STEP_EXECUTED,
                task_id=state.task_id,
                plan_status=state.plan.status,
                step_id=step.step_id,
                message="Etapa concluída com sucesso.",
                tool_result=tool_result.to_dict(),
            )

        failure_message = (
            tool_result.error
            or "A ferramenta falhou sem informar detalhes."
        )

        state.plan.fail_step(
            step.step_id,
            failure_message,
        )
        state.set_last_result(
            tool_result.to_dict()
        )
        state.add_event(
            TaskEventType.STEP_FAILED,
            failure_message,
            step_id=step.step_id,
            payload={
                "tool_result": tool_result.to_dict(),
                "will_retry": (
                    state.plan.get_step(
                        step.step_id
                    ).status
                    == StepStatus.PENDING
                ),
            },
        )

        if self.checkpoint_after_execution:
            state.create_checkpoint(
                reason="apos_falha",
                metadata={
                    "step_id": step.step_id,
                    "success": False,
                },
            )

        self._save(
            state,
            expected_revision=persisted_running_revision,
        )

        return ExecutionOutcome(
            outcome_type=(
                ExecutionOutcomeType.FAILED
                if state.plan.status == PlanStatus.FAILED
                else ExecutionOutcomeType.STEP_EXECUTED
            ),
            task_id=state.task_id,
            plan_status=state.plan.status,
            step_id=step.step_id,
            message=failure_message,
            tool_result=tool_result.to_dict(),
            metadata={
                "retry_pending": (
                    state.plan.get_step(
                        step.step_id
                    ).status
                    == StepStatus.PENDING
                ),
            },
        )

    def approve_pending(
        self,
        task_id: str,
        *,
        approved_by: str = "user",
        ttl_seconds: int | None = None,
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        request_id = state.pending_permission_request_id

        if request_id is None:
            raise TaskExecutionBlockedError(
                "A tarefa não possui confirmação pendente."
            )

        request = self.permission_manager.get_request(
            request_id
        )
        step_id = request.subject.step_id

        if step_id is None:
            raise TaskExecutorValidationError(
                "A solicitação de permissão não está ligada a uma etapa."
            )

        step = state.plan.get_step(
            step_id
        )

        if step.status != StepStatus.WAITING_CONFIRMATION:
            raise TaskExecutionBlockedError(
                "A etapa ligada à confirmação não está aguardando "
                "autorização."
            )

        token = self.permission_manager.approve(
            request_id,
            approved_by=approved_by,
            ttl_seconds=ttl_seconds,
        )

        state.approve_permission(
            token.authorization_id,
            step_id=step_id,
        )
        state.plan.approve_step(
            step_id
        )
        state.create_checkpoint(
            reason="confirmacao_aprovada",
            metadata={
                "step_id": step_id,
                "authorization_id": token.authorization_id,
            },
        )

        self._save(
            state,
            expected_revision=original_revision,
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.IDLE,
            task_id=state.task_id,
            plan_status=state.plan.status,
            step_id=step_id,
            authorization_id=token.authorization_id,
            message=(
                "Confirmação aprovada. A etapa está pronta "
                "para execução."
            ),
        )

    def deny_pending(
        self,
        task_id: str,
        *,
        reason: str = "Ação não autorizada pelo usuário.",
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        request_id = state.pending_permission_request_id

        if request_id is None:
            raise TaskExecutionBlockedError(
                "A tarefa não possui confirmação pendente."
            )

        request = self.permission_manager.get_request(
            request_id
        )
        step_id = request.subject.step_id

        if step_id is None:
            raise TaskExecutorValidationError(
                "A solicitação de permissão não está ligada a uma etapa."
            )

        self.permission_manager.deny(
            request_id,
            reason=reason,
        )
        state.deny_permission(
            reason=reason,
            step_id=step_id,
        )
        state.plan.reject_step(
            step_id,
            reason=reason,
        )
        state.create_checkpoint(
            reason="confirmacao_negada",
            metadata={
                "step_id": step_id,
                "request_id": request_id,
            },
        )

        self._save(
            state,
            expected_revision=original_revision,
        )

        outcome_type = (
            ExecutionOutcomeType.CANCELLED
            if state.plan.status == PlanStatus.CANCELLED
            else ExecutionOutcomeType.BLOCKED
        )

        return ExecutionOutcome(
            outcome_type=outcome_type,
            task_id=state.task_id,
            plan_status=state.plan.status,
            step_id=step_id,
            permission_request_id=request_id,
            message=reason,
        )

    def pause(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        state.plan.pause()
        state.add_event(
            TaskEventType.PLAN_PAUSED,
            "Tarefa pausada.",
        )
        state.create_checkpoint(
            reason="pausa"
        )

        self._save(
            state,
            expected_revision=original_revision,
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.PAUSED,
            task_id=state.task_id,
            plan_status=state.plan.status,
            message="Tarefa pausada.",
        )

    def resume(
        self,
        task_id: str,
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        state.plan.resume()
        state.add_event(
            TaskEventType.PLAN_RESUMED,
            "Tarefa retomada.",
        )
        state.create_checkpoint(
            reason="retomada"
        )

        self._save(
            state,
            expected_revision=original_revision,
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.IDLE,
            task_id=state.task_id,
            plan_status=state.plan.status,
            message="Tarefa retomada e pronta para continuar.",
        )

    def cancel(
        self,
        task_id: str,
        *,
        reason: str = "Tarefa cancelada pelo usuário.",
    ) -> ExecutionOutcome:
        state = self.load_state(
            task_id
        )
        original_revision = state.revision

        state.plan.cancel(
            reason=reason
        )
        state.pending_permission_request_id = None
        state.active_authorization_id = None
        state.add_event(
            TaskEventType.PLAN_CANCELLED,
            reason,
        )
        state.create_checkpoint(
            reason="cancelamento"
        )

        self._save(
            state,
            expected_revision=original_revision,
        )

        return ExecutionOutcome(
            outcome_type=ExecutionOutcomeType.CANCELLED,
            task_id=state.task_id,
            plan_status=state.plan.status,
            message=reason,
        )

    def run_until_blocked(
        self,
        task_id: str,
        *,
        max_steps: int = 50,
    ) -> BatchExecutionOutcome:
        if max_steps < 1 or max_steps > 1000:
            raise TaskExecutorValidationError(
                "max_steps deve estar entre 1 e 1000."
            )

        task_id = self._clean_task_id(
            task_id
        )
        outcomes: list[
            ExecutionOutcome
        ] = []

        for _ in range(
            max_steps
        ):
            outcome = self.execute_next(
                task_id
            )
            outcomes.append(
                outcome
            )

            if outcome.stopped:
                break

        return BatchExecutionOutcome(
            task_id=task_id,
            outcomes=tuple(
                outcomes
            ),
        )