from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Mapping

from core.planning import PlanStatus, StepStatus, TaskPlan


class TaskStateError(RuntimeError):
    """Erro geral ao manipular o estado de uma tarefa."""


class TaskStateValidationError(TaskStateError):
    """O estado, evento ou checkpoint recebido é inválido."""


class TaskEventType(StrEnum):
    CREATED = "created"
    PLAN_STARTED = "plan_started"
    PLAN_PAUSED = "plan_paused"
    PLAN_RESUMED = "plan_resumed"
    PLAN_COMPLETED = "plan_completed"
    PLAN_FAILED = "plan_failed"
    PLAN_CANCELLED = "plan_cancelled"
    STEP_READY = "step_ready"
    STEP_WAITING_CONFIRMATION = "step_waiting_confirmation"
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    STEP_SKIPPED = "step_skipped"
    STEP_CANCELLED = "step_cancelled"
    PERMISSION_REQUESTED = "permission_requested"
    PERMISSION_APPROVED = "permission_approved"
    PERMISSION_DENIED = "permission_denied"
    AUTHORIZATION_CONSUMED = "authorization_consumed"
    CHECKPOINT_CREATED = "checkpoint_created"
    RECOVERY_STARTED = "recovery_started"
    RECOVERY_COMPLETED = "recovery_completed"
    RECOVERY_FAILED = "recovery_failed"
    NOTE = "note"


def _utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat(
        timespec="seconds"
    )


def _clean_text(
    value: Any,
    *,
    field_name: str,
    required: bool = True,
) -> str:
    if value is None:
        if required:
            raise TaskStateValidationError(
                f"O campo '{field_name}' é obrigatório."
            )

        return ""

    text = str(
        value
    ).strip()

    if required and not text:
        raise TaskStateValidationError(
            f"O campo '{field_name}' não pode estar vazio."
        )

    return text


def _json_safe(
    value: Any,
) -> Any:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            default=str,
        )
        return json.loads(
            encoded
        )

    except (
        TypeError,
        ValueError,
        json.JSONDecodeError,
    ) as error:
        raise TaskStateValidationError(
            "O estado contém dados que não podem ser serializados em JSON."
        ) from error


def _json_object(
    value: Mapping[str, Any] | None,
    *,
    field_name: str,
) -> dict[str, Any]:
    if value is None:
        return {}

    if not isinstance(
        value,
        Mapping,
    ):
        raise TaskStateValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    copied = _json_safe(
        value
    )

    if not isinstance(
        copied,
        dict,
    ):
        raise TaskStateValidationError(
            f"O campo '{field_name}' deve ser um objeto."
        )

    return copied


@dataclass(frozen=True, slots=True)
class TaskEvent:
    event_id: str
    event_type: TaskEventType
    message: str
    created_at: str = field(
        default_factory=_utc_now
    )
    step_id: str | None = None
    payload: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        event_id = _clean_text(
            self.event_id,
            field_name="event_id",
        )

        try:
            event_type = TaskEventType(
                self.event_type
            )

        except ValueError as error:
            raise TaskStateValidationError(
                "Tipo de evento inválido."
            ) from error

        message = _clean_text(
            self.message,
            field_name="message",
        )

        created_at = _clean_text(
            self.created_at,
            field_name="created_at",
        )

        step_id = (
            _clean_text(
                self.step_id,
                field_name="step_id",
            )
            if self.step_id is not None
            else None
        )

        payload = _json_object(
            self.payload,
            field_name="payload",
        )

        object.__setattr__(
            self,
            "event_id",
            event_id,
        )
        object.__setattr__(
            self,
            "event_type",
            event_type,
        )
        object.__setattr__(
            self,
            "message",
            message,
        )
        object.__setattr__(
            self,
            "created_at",
            created_at,
        )
        object.__setattr__(
            self,
            "step_id",
            step_id,
        )
        object.__setattr__(
            self,
            "payload",
            payload,
        )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "message": self.message,
            "created_at": self.created_at,
            "step_id": self.step_id,
            "payload": _json_safe(
                self.payload
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> TaskEvent:
        if not isinstance(
            data,
            Mapping,
        ):
            raise TaskStateValidationError(
                "O evento deve ser um objeto."
            )

        return cls(
            event_id=_clean_text(
                data.get("event_id"),
                field_name="event_id",
            ),
            event_type=TaskEventType(
                data.get("event_type")
            ),
            message=_clean_text(
                data.get("message"),
                field_name="message",
            ),
            created_at=_clean_text(
                data.get(
                    "created_at",
                    _utc_now(),
                ),
                field_name="created_at",
            ),
            step_id=data.get(
                "step_id"
            ),
            payload=_json_object(
                data.get(
                    "payload",
                    {},
                ),
                field_name="payload",
            ),
        )


@dataclass(frozen=True, slots=True)
class TaskCheckpoint:
    checkpoint_id: str
    task_id: str
    revision: int
    plan_snapshot: dict[str, Any]
    created_at: str = field(
        default_factory=_utc_now
    )
    reason: str = "checkpoint"
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        checkpoint_id = _clean_text(
            self.checkpoint_id,
            field_name="checkpoint_id",
        )
        task_id = _clean_text(
            self.task_id,
            field_name="task_id",
        )
        reason = _clean_text(
            self.reason,
            field_name="reason",
        )
        created_at = _clean_text(
            self.created_at,
            field_name="created_at",
        )

        if self.revision < 0:
            raise TaskStateValidationError(
                "A revisão do checkpoint não pode ser negativa."
            )

        plan_snapshot = _json_object(
            self.plan_snapshot,
            field_name="plan_snapshot",
        )
        metadata = _json_object(
            self.metadata,
            field_name="metadata",
        )

        object.__setattr__(
            self,
            "checkpoint_id",
            checkpoint_id,
        )
        object.__setattr__(
            self,
            "task_id",
            task_id,
        )
        object.__setattr__(
            self,
            "reason",
            reason,
        )
        object.__setattr__(
            self,
            "created_at",
            created_at,
        )
        object.__setattr__(
            self,
            "plan_snapshot",
            plan_snapshot,
        )
        object.__setattr__(
            self,
            "metadata",
            metadata,
        )

    def restore_plan(
        self,
    ) -> TaskPlan:
        return TaskPlan.from_dict(
            self.plan_snapshot
        )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "task_id": self.task_id,
            "revision": self.revision,
            "plan_snapshot": _json_safe(
                self.plan_snapshot
            ),
            "created_at": self.created_at,
            "reason": self.reason,
            "metadata": _json_safe(
                self.metadata
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> TaskCheckpoint:
        if not isinstance(
            data,
            Mapping,
        ):
            raise TaskStateValidationError(
                "O checkpoint deve ser um objeto."
            )

        return cls(
            checkpoint_id=_clean_text(
                data.get("checkpoint_id"),
                field_name="checkpoint_id",
            ),
            task_id=_clean_text(
                data.get("task_id"),
                field_name="task_id",
            ),
            revision=int(
                data.get(
                    "revision",
                    0,
                )
            ),
            plan_snapshot=_json_object(
                data.get(
                    "plan_snapshot",
                    {},
                ),
                field_name="plan_snapshot",
            ),
            created_at=_clean_text(
                data.get(
                    "created_at",
                    _utc_now(),
                ),
                field_name="created_at",
            ),
            reason=_clean_text(
                data.get(
                    "reason",
                    "checkpoint",
                ),
                field_name="reason",
            ),
            metadata=_json_object(
                data.get(
                    "metadata",
                    {},
                ),
                field_name="metadata",
            ),
        )


@dataclass(slots=True)
class TaskState:
    """
    Estado persistível de uma tarefa planejada.

    TaskPlan continua sendo a fonte de verdade das etapas. TaskState adiciona
    revisão, histórico de eventos, checkpoints, permissões pendentes e dados
    necessários para retomada segura.
    """

    task_id: str
    plan: TaskPlan
    revision: int = 0
    created_at: str = field(
        default_factory=_utc_now
    )
    updated_at: str = field(
        default_factory=_utc_now
    )
    last_checkpoint_id: str | None = None
    pending_permission_request_id: str | None = None
    active_authorization_id: str | None = None
    last_result: dict[str, Any] | None = None
    events: list[TaskEvent] = field(
        default_factory=list
    )
    checkpoints: list[TaskCheckpoint] = field(
        default_factory=list
    )
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.task_id = _clean_text(
            self.task_id,
            field_name="task_id",
        )

        if not isinstance(
            self.plan,
            TaskPlan,
        ):
            raise TaskStateValidationError(
                "plan deve ser uma instância de TaskPlan."
            )

        if self.revision < 0:
            raise TaskStateValidationError(
                "revision não pode ser negativa."
            )

        self.created_at = _clean_text(
            self.created_at,
            field_name="created_at",
        )
        self.updated_at = _clean_text(
            self.updated_at,
            field_name="updated_at",
        )

        self.last_checkpoint_id = self._optional_text(
            self.last_checkpoint_id,
            field_name="last_checkpoint_id",
        )
        self.pending_permission_request_id = self._optional_text(
            self.pending_permission_request_id,
            field_name="pending_permission_request_id",
        )
        self.active_authorization_id = self._optional_text(
            self.active_authorization_id,
            field_name="active_authorization_id",
        )

        if self.last_result is not None:
            self.last_result = _json_object(
                self.last_result,
                field_name="last_result",
            )

        self.metadata = _json_object(
            self.metadata,
            field_name="metadata",
        )

        if not all(
            isinstance(
                event,
                TaskEvent,
            )
            for event in self.events
        ):
            raise TaskStateValidationError(
                "Todos os eventos devem ser instâncias de TaskEvent."
            )

        if not all(
            isinstance(
                checkpoint,
                TaskCheckpoint,
            )
            for checkpoint in self.checkpoints
        ):
            raise TaskStateValidationError(
                "Todos os checkpoints devem ser instâncias "
                "de TaskCheckpoint."
            )

        self._validate_checkpoint_ownership()

    @staticmethod
    def _optional_text(
        value: str | None,
        *,
        field_name: str,
    ) -> str | None:
        if value is None:
            return None

        return _clean_text(
            value,
            field_name=field_name,
        )

    @classmethod
    def create(
        cls,
        plan: TaskPlan,
        *,
        task_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskState:
        state = cls(
            task_id=(
                task_id.strip()
                if task_id is not None
                else uuid.uuid4().hex
            ),
            plan=plan,
            metadata=_json_object(
                metadata,
                field_name="metadata",
            ),
        )

        state.add_event(
            TaskEventType.CREATED,
            "Tarefa criada.",
            payload={
                "plan_id": plan.plan_id,
                "status": plan.status.value,
            },
        )
        state.create_checkpoint(
            reason="estado_inicial"
        )

        return state

    @property
    def status(
        self,
    ) -> PlanStatus:
        return self.plan.status

    @property
    def is_terminal(
        self,
    ) -> bool:
        return self.plan.status in {
            PlanStatus.COMPLETED,
            PlanStatus.FAILED,
            PlanStatus.CANCELLED,
        }

    @property
    def may_resume(
        self,
    ) -> bool:
        return self.plan.status in {
            PlanStatus.READY,
            PlanStatus.RUNNING,
            PlanStatus.PAUSED,
        }

    def _touch(
        self,
        *,
        increment_revision: bool = True,
    ) -> None:
        if increment_revision:
            self.revision += 1

        self.updated_at = _utc_now()

    def _validate_checkpoint_ownership(
        self,
    ) -> None:
        identifiers: set[str] = set()

        for checkpoint in self.checkpoints:
            if checkpoint.task_id != self.task_id:
                raise TaskStateValidationError(
                    "Um checkpoint pertence a outra tarefa."
                )

            if checkpoint.checkpoint_id in identifiers:
                raise TaskStateValidationError(
                    "Há checkpoints duplicados no estado."
                )

            identifiers.add(
                checkpoint.checkpoint_id
            )

        if (
            self.last_checkpoint_id is not None
            and self.last_checkpoint_id not in identifiers
        ):
            raise TaskStateValidationError(
                "last_checkpoint_id aponta para um checkpoint inexistente."
            )

    def add_event(
        self,
        event_type: TaskEventType,
        message: str,
        *,
        step_id: str | None = None,
        payload: Mapping[str, Any] | None = None,
    ) -> TaskEvent:
        event = TaskEvent(
            event_id=uuid.uuid4().hex,
            event_type=event_type,
            message=message,
            step_id=step_id,
            payload=_json_object(
                payload,
                field_name="payload",
            ),
        )

        self.events.append(
            event
        )
        self._touch()

        return event

    def create_checkpoint(
        self,
        *,
        reason: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> TaskCheckpoint:
        checkpoint = TaskCheckpoint(
            checkpoint_id=uuid.uuid4().hex,
            task_id=self.task_id,
            revision=self.revision,
            plan_snapshot=self.plan.to_dict(),
            reason=reason,
            metadata=_json_object(
                metadata,
                field_name="metadata",
            ),
        )

        self.checkpoints.append(
            checkpoint
        )
        self.last_checkpoint_id = checkpoint.checkpoint_id
        self._touch()

        self.add_event(
            TaskEventType.CHECKPOINT_CREATED,
            f"Checkpoint criado: {reason}.",
            payload={
                "checkpoint_id": checkpoint.checkpoint_id,
                "revision": checkpoint.revision,
            },
        )

        return checkpoint

    def get_checkpoint(
        self,
        checkpoint_id: str,
    ) -> TaskCheckpoint:
        checkpoint_id = _clean_text(
            checkpoint_id,
            field_name="checkpoint_id",
        )

        for checkpoint in self.checkpoints:
            if checkpoint.checkpoint_id == checkpoint_id:
                return checkpoint

        raise TaskStateError(
            f"O checkpoint '{checkpoint_id}' não existe."
        )

    def latest_checkpoint(
        self,
    ) -> TaskCheckpoint | None:
        if self.last_checkpoint_id is None:
            return None

        return self.get_checkpoint(
            self.last_checkpoint_id
        )

    def restore_checkpoint(
        self,
        checkpoint_id: str,
        *,
        record_event: bool = True,
    ) -> TaskCheckpoint:
        checkpoint = self.get_checkpoint(
            checkpoint_id
        )

        self.plan = checkpoint.restore_plan()
        self.pending_permission_request_id = None
        self.active_authorization_id = None
        self.last_result = None
        self._touch()

        if record_event:
            self.add_event(
                TaskEventType.RECOVERY_COMPLETED,
                "Estado restaurado a partir de um checkpoint.",
                payload={
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "checkpoint_revision": checkpoint.revision,
                },
            )

        return checkpoint

    def set_pending_permission(
        self,
        request_id: str,
        *,
        step_id: str | None = None,
    ) -> None:
        self.pending_permission_request_id = _clean_text(
            request_id,
            field_name="request_id",
        )
        self.active_authorization_id = None
        self._touch()

        self.add_event(
            TaskEventType.PERMISSION_REQUESTED,
            "A tarefa está aguardando confirmação do usuário.",
            step_id=step_id,
            payload={
                "request_id": self.pending_permission_request_id,
            },
        )

    def approve_permission(
        self,
        authorization_id: str,
        *,
        step_id: str | None = None,
    ) -> None:
        authorization_id = _clean_text(
            authorization_id,
            field_name="authorization_id",
        )

        previous_request_id = self.pending_permission_request_id
        self.pending_permission_request_id = None
        self.active_authorization_id = authorization_id
        self._touch()

        self.add_event(
            TaskEventType.PERMISSION_APPROVED,
            "A confirmação foi aprovada.",
            step_id=step_id,
            payload={
                "request_id": previous_request_id,
                "authorization_id": authorization_id,
            },
        )

    def deny_permission(
        self,
        *,
        reason: str,
        step_id: str | None = None,
    ) -> None:
        reason = _clean_text(
            reason,
            field_name="reason",
        )

        previous_request_id = self.pending_permission_request_id
        self.pending_permission_request_id = None
        self.active_authorization_id = None
        self._touch()

        self.add_event(
            TaskEventType.PERMISSION_DENIED,
            reason,
            step_id=step_id,
            payload={
                "request_id": previous_request_id,
            },
        )

    def consume_authorization(
        self,
        *,
        step_id: str | None = None,
    ) -> str:
        if self.active_authorization_id is None:
            raise TaskStateError(
                "A tarefa não possui uma autorização ativa."
            )

        authorization_id = self.active_authorization_id
        self.active_authorization_id = None
        self._touch()

        self.add_event(
            TaskEventType.AUTHORIZATION_CONSUMED,
            "A autorização da etapa foi consumida.",
            step_id=step_id,
            payload={
                "authorization_id": authorization_id,
            },
        )

        return authorization_id

    def set_last_result(
        self,
        result: Mapping[str, Any] | None,
    ) -> None:
        self.last_result = (
            _json_object(
                result,
                field_name="last_result",
            )
            if result is not None
            else None
        )
        self._touch()

    def synchronize_plan_events(
        self,
    ) -> None:
        """
        Registra um resumo do estado atual do plano.

        O método é intencionalmente explícito; ele não tenta reconstruir
        automaticamente transições antigas que não tenham sido observadas.
        """

        event_type_by_status = {
            PlanStatus.RUNNING: TaskEventType.PLAN_STARTED,
            PlanStatus.PAUSED: TaskEventType.PLAN_PAUSED,
            PlanStatus.COMPLETED: TaskEventType.PLAN_COMPLETED,
            PlanStatus.FAILED: TaskEventType.PLAN_FAILED,
            PlanStatus.CANCELLED: TaskEventType.PLAN_CANCELLED,
        }

        event_type = event_type_by_status.get(
            self.plan.status
        )

        if event_type is not None:
            self.add_event(
                event_type,
                f"Plano no estado '{self.plan.status.value}'.",
                payload={
                    "plan_id": self.plan.plan_id,
                    "status": self.plan.status.value,
                },
            )

    def summarize_steps(
        self,
    ) -> dict[str, int]:
        counts = {
            status.value: 0
            for status in StepStatus
        }

        for step in self.plan.steps:
            counts[
                step.status.value
            ] += 1

        return counts

    def progress(
        self,
    ) -> tuple[int, int]:
        return self.plan.progress()

    def format_report(
        self,
    ) -> str:
        completed, total = self.progress()

        return (
            f"Tarefa: {self.task_id}\n"
            f"Plano: {self.plan.plan_id}\n"
            f"Status: {self.plan.status.value}\n"
            f"Revisão: {self.revision}\n"
            f"Progresso: {completed}/{total}\n"
            f"Permissão pendente: "
            f"{self.pending_permission_request_id or '-'}\n"
            f"Autorização ativa: "
            f"{self.active_authorization_id or '-'}\n"
            f"Último checkpoint: "
            f"{self.last_checkpoint_id or '-'}\n"
            f"Eventos: {len(self.events)}\n"
            f"Checkpoints: {len(self.checkpoints)}\n"
            f"Atualizado em: {self.updated_at}"
        )

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "plan": self.plan.to_dict(),
            "revision": self.revision,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_checkpoint_id": self.last_checkpoint_id,
            "pending_permission_request_id": (
                self.pending_permission_request_id
            ),
            "active_authorization_id": self.active_authorization_id,
            "last_result": _json_safe(
                self.last_result
            ),
            "events": [
                event.to_dict()
                for event in self.events
            ],
            "checkpoints": [
                checkpoint.to_dict()
                for checkpoint in self.checkpoints
            ],
            "metadata": _json_safe(
                self.metadata
            ),
        }

    def to_json(
        self,
        *,
        indent: int | None = 2,
    ) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            indent=indent,
        )

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> TaskState:
        if not isinstance(
            data,
            Mapping,
        ):
            raise TaskStateValidationError(
                "O estado da tarefa deve ser um objeto."
            )

        plan_data = data.get(
            "plan"
        )

        if not isinstance(
            plan_data,
            Mapping,
        ):
            raise TaskStateValidationError(
                "O campo 'plan' deve ser um objeto."
            )

        raw_events = data.get(
            "events",
            [],
        )
        raw_checkpoints = data.get(
            "checkpoints",
            [],
        )

        if not isinstance(
            raw_events,
            list,
        ):
            raise TaskStateValidationError(
                "O campo 'events' deve ser uma lista."
            )

        if not isinstance(
            raw_checkpoints,
            list,
        ):
            raise TaskStateValidationError(
                "O campo 'checkpoints' deve ser uma lista."
            )

        return cls(
            task_id=_clean_text(
                data.get("task_id"),
                field_name="task_id",
            ),
            plan=TaskPlan.from_dict(
                dict(
                    plan_data
                )
            ),
            revision=int(
                data.get(
                    "revision",
                    0,
                )
            ),
            created_at=_clean_text(
                data.get(
                    "created_at",
                    _utc_now(),
                ),
                field_name="created_at",
            ),
            updated_at=_clean_text(
                data.get(
                    "updated_at",
                    _utc_now(),
                ),
                field_name="updated_at",
            ),
            last_checkpoint_id=data.get(
                "last_checkpoint_id"
            ),
            pending_permission_request_id=data.get(
                "pending_permission_request_id"
            ),
            active_authorization_id=data.get(
                "active_authorization_id"
            ),
            last_result=(
                _json_object(
                    data.get("last_result"),
                    field_name="last_result",
                )
                if data.get("last_result") is not None
                else None
            ),
            events=[
                TaskEvent.from_dict(
                    item
                )
                for item in raw_events
            ],
            checkpoints=[
                TaskCheckpoint.from_dict(
                    item
                )
                for item in raw_checkpoints
            ],
            metadata=_json_object(
                data.get(
                    "metadata",
                    {},
                ),
                field_name="metadata",
            ),
        )

    @classmethod
    def from_json(
        cls,
        text: str,
    ) -> TaskState:
        try:
            data = json.loads(
                text
            )

        except json.JSONDecodeError as error:
            raise TaskStateValidationError(
                "JSON de estado inválido em "
                f"linha {error.lineno}, coluna {error.colno}: "
                f"{error.msg}"
            ) from error

        if not isinstance(
            data,
            dict,
        ):
            raise TaskStateValidationError(
                "O JSON de estado deve conter um objeto."
            )

        return cls.from_dict(
            data
        )