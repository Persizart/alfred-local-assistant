from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from core.planning import PlanStatus, RiskLevel, StepStatus
from core.task_state import TaskEventType, TaskState
from core.task_store import TaskSummary


class RecoveryError(RuntimeError):
    """Erro geral ao recuperar tarefas interrompidas."""


class RecoveryValidationError(RecoveryError):
    """A política ou o estado de recuperação é inválido."""


class TaskStoreProtocol(Protocol):
    def load(
        self,
        task_id: str,
    ) -> TaskState:
        """Carrega uma tarefa persistida."""

    def save(
        self,
        state: TaskState,
        *,
        expected_revision: int | None = None,
    ) -> None:
        """Salva uma tarefa persistida."""

    def list_recoverable(
        self,
        *,
        limit: int = 100,
    ) -> tuple[TaskSummary, ...]:
        """Lista tarefas que podem precisar de recuperação."""


@dataclass(frozen=True, slots=True)
class RecoveryPolicy:
    """
    Política conservadora para tarefas interrompidas.

    Por padrão, etapas que estavam em execução não são repetidas
    automaticamente. Apenas etapas explicitamente marcadas como idempotentes
    em step.metadata["idempotent"] podem voltar para PENDING.
    """

    pause_recovered_tasks: bool = True
    clear_pending_permissions: bool = True
    clear_active_authorizations: bool = True
    retry_idempotent_steps: bool = True
    retry_low_risk_only: bool = True
    checkpoint_after_recovery: bool = True
    maximum_batch_size: int = 100

    def __post_init__(self) -> None:
        if self.maximum_batch_size < 1:
            raise RecoveryValidationError(
                "maximum_batch_size deve ser maior ou igual a 1."
            )

        if self.maximum_batch_size > 1000:
            raise RecoveryValidationError(
                "maximum_batch_size não pode ultrapassar 1000."
            )


@dataclass(frozen=True, slots=True)
class RecoveredStep:
    step_id: str
    previous_status: StepStatus
    current_status: StepStatus
    retried: bool
    reason: str

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "previous_status": self.previous_status.value,
            "current_status": self.current_status.value,
            "retried": self.retried,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class RecoveryReport:
    task_id: str
    previous_plan_status: PlanStatus
    current_plan_status: PlanStatus
    changed: bool
    recovered_steps: tuple[RecoveredStep, ...] = ()
    cleared_permission_request_id: str | None = None
    cleared_authorization_id: str | None = None
    checkpoint_id: str | None = None
    message: str = ""
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "previous_plan_status": self.previous_plan_status.value,
            "current_plan_status": self.current_plan_status.value,
            "changed": self.changed,
            "recovered_steps": [
                step.to_dict()
                for step in self.recovered_steps
            ],
            "cleared_permission_request_id": (
                self.cleared_permission_request_id
            ),
            "cleared_authorization_id": (
                self.cleared_authorization_id
            ),
            "checkpoint_id": self.checkpoint_id,
            "message": self.message,
            "metadata": dict(
                self.metadata
            ),
        }

    def format_report(
        self,
    ) -> str:
        step_lines = (
            "\n".join(
                (
                    f"- {step.step_id}: "
                    f"{step.previous_status.value} -> "
                    f"{step.current_status.value}; "
                    f"{step.reason}"
                )
                for step in self.recovered_steps
            )
            if self.recovered_steps
            else "- nenhuma etapa precisou de correção"
        )

        return (
            f"Tarefa: {self.task_id}\n"
            f"Status anterior: {self.previous_plan_status.value}\n"
            f"Status atual: {self.current_plan_status.value}\n"
            f"Alterada: {'sim' if self.changed else 'não'}\n"
            f"Mensagem: {self.message}\n"
            f"Etapas:\n{step_lines}"
        )


@dataclass(frozen=True, slots=True)
class BatchRecoveryReport:
    reports: tuple[RecoveryReport, ...]
    failures: tuple[tuple[str, str], ...] = ()

    @property
    def recovered_count(
        self,
    ) -> int:
        return sum(
            1
            for report in self.reports
            if report.changed
        )

    @property
    def unchanged_count(
        self,
    ) -> int:
        return sum(
            1
            for report in self.reports
            if not report.changed
        )

    @property
    def failure_count(
        self,
    ) -> int:
        return len(
            self.failures
        )

    def format_report(
        self,
    ) -> str:
        return (
            "Recuperação em lote\n"
            f"Recuperadas: {self.recovered_count}\n"
            f"Sem alterações: {self.unchanged_count}\n"
            f"Falhas: {self.failure_count}"
        )


class TaskRecoveryManager:
    """
    Recupera tarefas persistidas após encerramento inesperado.

    Regras de segurança:
    - uma etapa RUNNING nunca é considerada concluída;
    - autorizações antigas são descartadas por padrão;
    - repetição automática somente ocorre para etapas explicitamente
      idempotentes e com tentativas restantes;
    - tarefas recuperadas ficam pausadas por padrão;
    - o estado é salvo com controle otimista de revisão.
    """

    def __init__(
        self,
        store: TaskStoreProtocol,
        *,
        policy: RecoveryPolicy | None = None,
    ) -> None:
        self.store = store
        self.policy = (
            policy
            if policy is not None
            else RecoveryPolicy()
        )

    @staticmethod
    def _is_idempotent(
        step_metadata: dict[str, Any],
    ) -> bool:
        return (
            step_metadata.get(
                "idempotent"
            )
            is True
        )

    def _may_retry_interrupted_step(
        self,
        state: TaskState,
        step_id: str,
    ) -> bool:
        step = state.plan.get_step(
            step_id
        )

        if not self.policy.retry_idempotent_steps:
            return False

        if not self._is_idempotent(
            step.metadata
        ):
            return False

        if (
            self.policy.retry_low_risk_only
            and step.risk_level != RiskLevel.LOW
        ):
            return False

        return step.attempts < step.max_attempts

    def _recover_running_step(
        self,
        state: TaskState,
        step_id: str,
    ) -> RecoveredStep:
        step = state.plan.get_step(
            step_id
        )
        previous_status = step.status

        if previous_status != StepStatus.RUNNING:
            raise RecoveryValidationError(
                f"A etapa '{step_id}' não está em execução."
            )

        interruption_message = (
            "A execução foi interrompida antes de registrar "
            "um resultado definitivo."
        )

        step.status = StepStatus.FAILED
        step.result = None
        step.error = interruption_message
        step.finished_at = None

        if state.plan.current_step_id == step.step_id:
            state.plan.current_step_id = None

        if self._may_retry_interrupted_step(
            state,
            step.step_id,
        ):
            step.reset_for_retry()

            return RecoveredStep(
                step_id=step.step_id,
                previous_status=previous_status,
                current_status=step.status,
                retried=True,
                reason=(
                    "Etapa idempotente de baixo risco devolvida "
                    "para a fila de execução."
                ),
            )

        return RecoveredStep(
            step_id=step.step_id,
            previous_status=previous_status,
            current_status=step.status,
            retried=False,
            reason=(
                "Etapa marcada como falha para evitar repetição "
                "automática de possíveis efeitos colaterais."
            ),
        )

    @staticmethod
    def _has_unrecoverable_failure(
        state: TaskState,
    ) -> bool:
        return any(
            step.status == StepStatus.FAILED
            and not step.may_retry
            for step in state.plan.steps
        )

    def _normalize_plan_status(
        self,
        state: TaskState,
    ) -> None:
        plan = state.plan

        if all(
            step.status == StepStatus.COMPLETED
            for step in plan.steps
        ):
            plan.status = PlanStatus.COMPLETED
            plan.current_step_id = None
            plan.error = None
            return

        if self._has_unrecoverable_failure(
            state
        ):
            plan.status = PlanStatus.FAILED
            plan.current_step_id = None

            if not plan.error:
                plan.error = (
                    "A tarefa contém uma etapa interrompida "
                    "que não pode ser repetida automaticamente."
                )

            return

        if self.policy.pause_recovered_tasks:
            plan.status = PlanStatus.PAUSED
        else:
            plan.status = PlanStatus.READY

        plan.current_step_id = None
        plan.error = None

    def recover_state(
        self,
        state: TaskState,
        *,
        persist: bool = True,
    ) -> RecoveryReport:
        if not isinstance(
            state,
            TaskState,
        ):
            raise RecoveryValidationError(
                "state deve ser uma instância de TaskState."
            )

        original_revision = state.revision
        previous_plan_status = state.plan.status
        recovered_steps: list[
            RecoveredStep
        ] = []
        cleared_permission_request_id: str | None = None
        cleared_authorization_id: str | None = None
        changed = False

        state.add_event(
            TaskEventType.RECOVERY_STARTED,
            "Recuperação da tarefa iniciada.",
            payload={
                "previous_plan_status": (
                    previous_plan_status.value
                ),
            },
        )
        changed = True

        running_steps = [
            step.step_id
            for step in state.plan.steps
            if step.status == StepStatus.RUNNING
        ]

        for step_id in running_steps:
            recovered_step = self._recover_running_step(
                state,
                step_id,
            )
            recovered_steps.append(
                recovered_step
            )
            changed = True

        if (
            self.policy.clear_pending_permissions
            and state.pending_permission_request_id is not None
        ):
            cleared_permission_request_id = (
                state.pending_permission_request_id
            )
            state.pending_permission_request_id = None
            changed = True

        if (
            self.policy.clear_active_authorizations
            and state.active_authorization_id is not None
        ):
            cleared_authorization_id = (
                state.active_authorization_id
            )
            state.active_authorization_id = None
            changed = True

        if previous_plan_status in {
            PlanStatus.RUNNING,
            PlanStatus.READY,
            PlanStatus.PAUSED,
        } or recovered_steps:
            self._normalize_plan_status(
                state
            )
            changed = True

        checkpoint_id: str | None = None

        if changed:
            state.add_event(
                TaskEventType.RECOVERY_COMPLETED,
                "Recuperação da tarefa concluída.",
                payload={
                    "previous_plan_status": (
                        previous_plan_status.value
                    ),
                    "current_plan_status": (
                        state.plan.status.value
                    ),
                    "recovered_steps": [
                        step.to_dict()
                        for step in recovered_steps
                    ],
                    "cleared_permission_request_id": (
                        cleared_permission_request_id
                    ),
                    "cleared_authorization_id": (
                        cleared_authorization_id
                    ),
                },
            )

            if self.policy.checkpoint_after_recovery:
                checkpoint = state.create_checkpoint(
                    reason="recuperacao"
                )
                checkpoint_id = checkpoint.checkpoint_id

        if persist and changed:
            self.store.save(
                state,
                expected_revision=original_revision,
            )

        if recovered_steps:
            message = (
                "A tarefa foi recuperada com correção de etapas "
                "interrompidas."
            )
        elif previous_plan_status in {
            PlanStatus.RUNNING,
            PlanStatus.READY,
            PlanStatus.PAUSED,
        }:
            message = (
                "A tarefa recuperável foi normalizada e persistida."
            )
        else:
            message = (
                "A tarefa já estava encerrada; apenas o evento "
                "de verificação foi registrado."
            )

        return RecoveryReport(
            task_id=state.task_id,
            previous_plan_status=previous_plan_status,
            current_plan_status=state.plan.status,
            changed=changed,
            recovered_steps=tuple(
                recovered_steps
            ),
            cleared_permission_request_id=(
                cleared_permission_request_id
            ),
            cleared_authorization_id=(
                cleared_authorization_id
            ),
            checkpoint_id=checkpoint_id,
            message=message,
        )

    def recover_task(
        self,
        task_id: str,
    ) -> RecoveryReport:
        task_id = str(
            task_id
        ).strip()

        if not task_id:
            raise RecoveryValidationError(
                "task_id não pode estar vazio."
            )

        state = self.store.load(
            task_id
        )

        return self.recover_state(
            state,
            persist=True,
        )

    def recover_all(
        self,
        *,
        limit: int | None = None,
    ) -> BatchRecoveryReport:
        batch_limit = (
            self.policy.maximum_batch_size
            if limit is None
            else int(
                limit
            )
        )

        if batch_limit < 1:
            raise RecoveryValidationError(
                "limit deve ser maior ou igual a 1."
            )

        if batch_limit > self.policy.maximum_batch_size:
            raise RecoveryValidationError(
                "limit ultrapassa o limite da política de recuperação."
            )

        summaries = self.store.list_recoverable(
            limit=batch_limit
        )

        reports: list[
            RecoveryReport
        ] = []
        failures: list[
            tuple[str, str]
        ] = []

        for summary in summaries:
            try:
                reports.append(
                    self.recover_task(
                        summary.task_id
                    )
                )

            except Exception as error:
                failures.append(
                    (
                        summary.task_id,
                        f"{type(error).__name__}: {error}",
                    )
                )

        return BatchRecoveryReport(
            reports=tuple(
                reports
            ),
            failures=tuple(
                failures
            ),
        )