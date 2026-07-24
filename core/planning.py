from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Protocol


class PlanningError(RuntimeError):
    """Erro ao criar, validar ou atualizar um plano de tarefas."""


class PlanValidationError(PlanningError):
    """O plano não respeita as regras estruturais ou de segurança."""


class PlanStatus(StrEnum):
    DRAFT = "draft"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(StrEnum):
    PENDING = "pending"
    WAITING_CONFIRMATION = "waiting_confirmation"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


TERMINAL_STEP_STATUSES = {
    StepStatus.COMPLETED,
    StepStatus.FAILED,
    StepStatus.SKIPPED,
    StepStatus.CANCELLED,
}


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
            raise PlanValidationError(
                f"O campo '{field_name}' é obrigatório."
            )

        return ""

    text = str(
        value
    ).strip()

    if required and not text:
        raise PlanValidationError(
            f"O campo '{field_name}' não pode estar vazio."
        )

    return text


def _json_safe_copy(
    value: Any,
) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
        )

    except (TypeError, ValueError) as error:
        raise PlanValidationError(
            "O plano contém argumentos que não podem "
            "ser serializados em JSON."
        ) from error


@dataclass(slots=True)
class PlanStep:
    step_id: str
    title: str
    action: str
    arguments: dict[str, Any]
    agent: str
    dependencies: tuple[str, ...] = ()
    risk_level: RiskLevel = RiskLevel.LOW
    requires_confirmation: bool = False
    status: StepStatus = StepStatus.PENDING
    attempts: int = 0
    max_attempts: int = 1
    result: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.step_id = _clean_text(
            self.step_id,
            field_name="step_id",
        )

        self.title = _clean_text(
            self.title,
            field_name="title",
        )

        self.action = _clean_text(
            self.action,
            field_name="action",
        )

        self.agent = _clean_text(
            self.agent,
            field_name="agent",
        )

        if not isinstance(
            self.arguments,
            dict,
        ):
            raise PlanValidationError(
                "Os argumentos da etapa devem ser um objeto."
            )

        self.arguments = _json_safe_copy(
            self.arguments
        )

        self.dependencies = tuple(
            _clean_text(
                dependency,
                field_name="dependency",
            )
            for dependency in self.dependencies
        )

        if self.step_id in self.dependencies:
            raise PlanValidationError(
                f"A etapa '{self.step_id}' não pode "
                "depender dela mesma."
            )

        try:
            self.risk_level = RiskLevel(
                self.risk_level
            )

        except ValueError as error:
            raise PlanValidationError(
                "Nível de risco inválido na etapa "
                f"'{self.step_id}'."
            ) from error

        try:
            self.status = StepStatus(
                self.status
            )

        except ValueError as error:
            raise PlanValidationError(
                "Status inválido na etapa "
                f"'{self.step_id}'."
            ) from error

        if self.max_attempts < 1:
            raise PlanValidationError(
                "max_attempts deve ser maior ou igual a 1."
            )

        if self.attempts < 0:
            raise PlanValidationError(
                "attempts não pode ser negativo."
            )

        if self.attempts > self.max_attempts:
            raise PlanValidationError(
                "attempts não pode ser maior que max_attempts."
            )

        if self.risk_level in {
            RiskLevel.HIGH,
            RiskLevel.CRITICAL,
        }:
            self.requires_confirmation = True

        self.metadata = _json_safe_copy(
            self.metadata
        )

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STEP_STATUSES

    @property
    def may_retry(self) -> bool:
        return (
            self.status == StepStatus.FAILED
            and self.attempts < self.max_attempts
        )

    def reset_for_retry(self) -> None:
        if not self.may_retry:
            raise PlanningError(
                f"A etapa '{self.step_id}' não pode ser repetida."
            )

        self.status = StepStatus.PENDING
        self.result = None
        self.error = None
        self.started_at = None
        self.finished_at = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "title": self.title,
            "action": self.action,
            "arguments": _json_safe_copy(
                self.arguments
            ),
            "agent": self.agent,
            "dependencies": list(
                self.dependencies
            ),
            "risk_level": self.risk_level.value,
            "requires_confirmation": (
                self.requires_confirmation
            ),
            "status": self.status.value,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metadata": _json_safe_copy(
                self.metadata
            ),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> PlanStep:
        if not isinstance(
            data,
            dict,
        ):
            raise PlanValidationError(
                "A etapa deve ser um objeto JSON."
            )

        dependencies = data.get(
            "dependencies",
            [],
        )

        if dependencies is None:
            dependencies = []

        if not isinstance(
            dependencies,
            list,
        ):
            raise PlanValidationError(
                "dependencies deve ser uma lista."
            )

        return cls(
            step_id=_clean_text(
                data.get("step_id"),
                field_name="step_id",
            ),
            title=_clean_text(
                data.get("title"),
                field_name="title",
            ),
            action=_clean_text(
                data.get("action"),
                field_name="action",
            ),
            arguments=data.get(
                "arguments",
                {},
            ),
            agent=_clean_text(
                data.get("agent"),
                field_name="agent",
            ),
            dependencies=tuple(
                str(item)
                for item in dependencies
            ),
            risk_level=RiskLevel(
                data.get(
                    "risk_level",
                    RiskLevel.LOW.value,
                )
            ),
            requires_confirmation=bool(
                data.get(
                    "requires_confirmation",
                    False,
                )
            ),
            status=StepStatus(
                data.get(
                    "status",
                    StepStatus.PENDING.value,
                )
            ),
            attempts=int(
                data.get(
                    "attempts",
                    0,
                )
            ),
            max_attempts=int(
                data.get(
                    "max_attempts",
                    1,
                )
            ),
            result=data.get(
                "result"
            ),
            error=data.get(
                "error"
            ),
            started_at=data.get(
                "started_at"
            ),
            finished_at=data.get(
                "finished_at"
            ),
            metadata=data.get(
                "metadata",
                {},
            ),
        )


@dataclass(slots=True)
class TaskPlan:
    plan_id: str
    user_request: str
    summary: str
    steps: list[PlanStep]
    status: PlanStatus = PlanStatus.DRAFT
    created_at: str = field(
        default_factory=_utc_now
    )
    updated_at: str = field(
        default_factory=_utc_now
    )
    current_step_id: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        self.plan_id = _clean_text(
            self.plan_id,
            field_name="plan_id",
        )

        self.user_request = _clean_text(
            self.user_request,
            field_name="user_request",
        )

        self.summary = _clean_text(
            self.summary,
            field_name="summary",
        )

        if not isinstance(
            self.steps,
            list,
        ):
            raise PlanValidationError(
                "steps deve ser uma lista."
            )

        if not self.steps:
            raise PlanValidationError(
                "O plano deve possuir pelo menos uma etapa."
            )

        try:
            self.status = PlanStatus(
                self.status
            )

        except ValueError as error:
            raise PlanValidationError(
                "Status de plano inválido."
            ) from error

        self.metadata = _json_safe_copy(
            self.metadata
        )

        self.validate()

    def _touch(self) -> None:
        self.updated_at = _utc_now()

    def step_map(self) -> dict[str, PlanStep]:
        return {
            step.step_id: step
            for step in self.steps
        }

    def get_step(
        self,
        step_id: str,
    ) -> PlanStep:
        step_id = _clean_text(
            step_id,
            field_name="step_id",
        )

        step = self.step_map().get(
            step_id
        )

        if step is None:
            raise PlanningError(
                f"A etapa '{step_id}' não existe."
            )

        return step

    def validate(self) -> None:
        if not all(
            isinstance(step, PlanStep)
            for step in self.steps
        ):
            raise PlanValidationError(
                "Todas as etapas devem ser instâncias de PlanStep."
            )

        identifiers = [
            step.step_id
            for step in self.steps
        ]

        if len(
            identifiers
        ) != len(
            set(identifiers)
        ):
            raise PlanValidationError(
                "O plano contém identificadores de etapa duplicados."
            )

        known_identifiers = set(
            identifiers
        )

        for step in self.steps:
            unknown_dependencies = (
                set(step.dependencies)
                - known_identifiers
            )

            if unknown_dependencies:
                unknown_text = ", ".join(
                    sorted(
                        unknown_dependencies
                    )
                )

                raise PlanValidationError(
                    f"A etapa '{step.step_id}' depende de "
                    f"etapas inexistentes: {unknown_text}."
                )

        self._validate_acyclic()

        if (
            self.current_step_id is not None
            and self.current_step_id not in known_identifiers
        ):
            raise PlanValidationError(
                "current_step_id aponta para uma etapa inexistente."
            )

    def _validate_acyclic(self) -> None:
        step_by_id = self.step_map()
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(
            step_id: str,
        ) -> None:
            if step_id in visited:
                return

            if step_id in visiting:
                raise PlanValidationError(
                    "O plano contém uma dependência circular."
                )

            visiting.add(
                step_id
            )

            for dependency in step_by_id[
                step_id
            ].dependencies:
                visit(
                    dependency
                )

            visiting.remove(
                step_id
            )

            visited.add(
                step_id
            )

        for step_id in step_by_id:
            visit(
                step_id
            )

    def dependency_statuses(
        self,
        step: PlanStep,
    ) -> tuple[StepStatus, ...]:
        step_by_id = self.step_map()

        return tuple(
            step_by_id[
                dependency
            ].status
            for dependency in step.dependencies
        )

    def dependencies_completed(
        self,
        step: PlanStep,
    ) -> bool:
        return all(
            status == StepStatus.COMPLETED
            for status in self.dependency_statuses(
                step
            )
        )

    def has_failed_dependency(
        self,
        step: PlanStep,
    ) -> bool:
        return any(
            status in {
                StepStatus.FAILED,
                StepStatus.CANCELLED,
                StepStatus.SKIPPED,
            }
            for status in self.dependency_statuses(
                step
            )
        )

    def ready_steps(self) -> list[PlanStep]:
        ready: list[PlanStep] = []

        for step in self.steps:
            if step.status not in {
                StepStatus.PENDING,
                StepStatus.READY,
            }:
                continue

            if self.has_failed_dependency(
                step
            ):
                continue

            if not self.dependencies_completed(
                step
            ):
                continue

            if step.requires_confirmation:
                step.status = (
                    StepStatus.WAITING_CONFIRMATION
                )

                continue

            step.status = StepStatus.READY
            ready.append(
                step
            )

        self._touch()

        return ready

    def waiting_confirmation_steps(
        self,
    ) -> list[PlanStep]:
        self.ready_steps()

        return [
            step
            for step in self.steps
            if step.status
            == StepStatus.WAITING_CONFIRMATION
        ]

    def approve_step(
        self,
        step_id: str,
    ) -> PlanStep:
        step = self.get_step(
            step_id
        )

        if (
            step.status
            != StepStatus.WAITING_CONFIRMATION
        ):
            raise PlanningError(
                "A etapa não está aguardando confirmação."
            )

        if not self.dependencies_completed(
            step
        ):
            raise PlanningError(
                "As dependências da etapa ainda não foram concluídas."
            )

        step.requires_confirmation = False
        step.status = StepStatus.READY
        self._touch()

        return step

    def reject_step(
        self,
        step_id: str,
        *,
        reason: str | None = None,
    ) -> PlanStep:
        step = self.get_step(
            step_id
        )

        if (
            step.status
            != StepStatus.WAITING_CONFIRMATION
        ):
            raise PlanningError(
                "A etapa não está aguardando confirmação."
            )

        step.status = StepStatus.CANCELLED
        step.error = (
            reason.strip()
            if reason is not None
            and reason.strip()
            else "Etapa não autorizada pelo usuário."
        )
        step.finished_at = _utc_now()
        self._touch()
        self.refresh_status()

        return step

    def start(self) -> None:
        if self.status not in {
            PlanStatus.DRAFT,
            PlanStatus.READY,
            PlanStatus.PAUSED,
        }:
            raise PlanningError(
                f"O plano não pode iniciar no status '{self.status.value}'."
            )

        self.status = PlanStatus.RUNNING
        self.error = None
        self._touch()

    def pause(self) -> None:
        if self.status != PlanStatus.RUNNING:
            raise PlanningError(
                "Somente um plano em execução pode ser pausado."
            )

        if any(
            step.status == StepStatus.RUNNING
            for step in self.steps
        ):
            raise PlanningError(
                "Não é possível pausar enquanto uma etapa está em execução."
            )

        self.status = PlanStatus.PAUSED
        self._touch()

    def resume(self) -> None:
        if self.status != PlanStatus.PAUSED:
            raise PlanningError(
                "Somente um plano pausado pode ser retomado."
            )

        self.status = PlanStatus.RUNNING
        self._touch()

    def cancel(
        self,
        *,
        reason: str | None = None,
    ) -> None:
        if self.status in {
            PlanStatus.COMPLETED,
            PlanStatus.CANCELLED,
        }:
            raise PlanningError(
                "O plano já está encerrado."
            )

        for step in self.steps:
            if not step.is_terminal:
                step.status = StepStatus.CANCELLED
                step.error = (
                    reason.strip()
                    if reason is not None
                    and reason.strip()
                    else "Plano cancelado."
                )
                step.finished_at = _utc_now()

        self.status = PlanStatus.CANCELLED
        self.current_step_id = None
        self.error = (
            reason.strip()
            if reason is not None
            and reason.strip()
            else "Plano cancelado."
        )
        self._touch()

    def start_step(
        self,
        step_id: str,
    ) -> PlanStep:
        if self.status != PlanStatus.RUNNING:
            raise PlanningError(
                "O plano precisa estar em execução."
            )

        if any(
            step.status == StepStatus.RUNNING
            for step in self.steps
        ):
            raise PlanningError(
                "Outra etapa já está em execução."
            )

        step = self.get_step(
            step_id
        )

        if step.status != StepStatus.READY:
            raise PlanningError(
                "A etapa ainda não está pronta para execução."
            )

        if not self.dependencies_completed(
            step
        ):
            raise PlanningError(
                "As dependências da etapa não foram concluídas."
            )

        step.status = StepStatus.RUNNING
        step.attempts += 1
        step.started_at = _utc_now()
        step.finished_at = None
        step.result = None
        step.error = None
        self.current_step_id = step.step_id
        self._touch()

        return step

    def complete_step(
        self,
        step_id: str,
        result: str,
    ) -> PlanStep:
        step = self.get_step(
            step_id
        )

        if step.status != StepStatus.RUNNING:
            raise PlanningError(
                "A etapa não está em execução."
            )

        step.status = StepStatus.COMPLETED
        step.result = str(
            result
        )
        step.error = None
        step.finished_at = _utc_now()

        if self.current_step_id == step.step_id:
            self.current_step_id = None

        self._touch()
        self.refresh_status()

        return step

    def fail_step(
        self,
        step_id: str,
        error: str,
    ) -> PlanStep:
        step = self.get_step(
            step_id
        )

        if step.status != StepStatus.RUNNING:
            raise PlanningError(
                "A etapa não está em execução."
            )

        step.status = StepStatus.FAILED
        step.error = _clean_text(
            error,
            field_name="error",
        )
        step.result = None
        step.finished_at = _utc_now()

        if self.current_step_id == step.step_id:
            self.current_step_id = None

        self._touch()

        if step.may_retry:
            step.reset_for_retry()
        else:
            self.status = PlanStatus.FAILED
            self.error = (
                f"A etapa '{step.step_id}' falhou: "
                f"{step.error}"
            )

        self._touch()

        return step

    def skip_blocked_steps(self) -> None:
        changed = True

        while changed:
            changed = False

            for step in self.steps:
                if step.status not in {
                    StepStatus.PENDING,
                    StepStatus.READY,
                    StepStatus.WAITING_CONFIRMATION,
                }:
                    continue

                if self.has_failed_dependency(
                    step
                ):
                    step.status = StepStatus.SKIPPED
                    step.error = (
                        "Uma dependência não foi concluída."
                    )
                    step.finished_at = _utc_now()
                    changed = True

        self._touch()

    def refresh_status(self) -> PlanStatus:
        self.skip_blocked_steps()

        if all(
            step.status == StepStatus.COMPLETED
            for step in self.steps
        ):
            self.status = PlanStatus.COMPLETED
            self.current_step_id = None
            self.error = None
            self._touch()

            return self.status

        if any(
            step.status == StepStatus.FAILED
            and not step.may_retry
            for step in self.steps
        ):
            self.status = PlanStatus.FAILED
            self.current_step_id = None
            self._touch()

            return self.status

        if all(
            step.is_terminal
            for step in self.steps
        ):
            if any(
                step.status == StepStatus.CANCELLED
                for step in self.steps
            ):
                self.status = PlanStatus.CANCELLED
            else:
                self.status = PlanStatus.FAILED

            self.current_step_id = None
            self._touch()

            return self.status

        if self.status == PlanStatus.DRAFT:
            self.status = PlanStatus.READY

        self._touch()

        return self.status

    def progress(self) -> tuple[int, int]:
        completed = sum(
            1
            for step in self.steps
            if step.status == StepStatus.COMPLETED
        )

        return completed, len(
            self.steps
        )

    def format_report(self) -> str:
        completed, total = self.progress()

        step_lines: list[str] = []

        for step in self.steps:
            dependencies_text = (
                ", ".join(
                    step.dependencies
                )
                if step.dependencies
                else "-"
            )

            confirmation_text = (
                "sim"
                if step.requires_confirmation
                else "não"
            )

            step_lines.append(
                f"- [{step.status.value}] {step.step_id}: "
                f"{step.title}\n"
                f"  agente={step.agent}; ação={step.action}; "
                f"risco={step.risk_level.value}; "
                f"confirmação={confirmation_text}; "
                f"dependências={dependencies_text}"
            )

        error_text = (
            f"\nErro: {self.error}"
            if self.error
            else ""
        )

        return (
            f"Plano: {self.plan_id}\n"
            f"Status: {self.status.value}\n"
            f"Pedido: {self.user_request}\n"
            f"Resumo: {self.summary}\n"
            f"Progresso: {completed}/{total}\n"
            f"Criado em: {self.created_at}\n"
            f"Atualizado em: {self.updated_at}"
            f"{error_text}\n\n"
            f"Etapas:\n"
            + "\n".join(
                step_lines
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "user_request": self.user_request,
            "summary": self.summary,
            "status": self.status.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "current_step_id": self.current_step_id,
            "error": self.error,
            "metadata": _json_safe_copy(
                self.metadata
            ),
            "steps": [
                step.to_dict()
                for step in self.steps
            ],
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
        data: dict[str, Any],
    ) -> TaskPlan:
        if not isinstance(
            data,
            dict,
        ):
            raise PlanValidationError(
                "O plano deve ser um objeto JSON."
            )

        raw_steps = data.get(
            "steps"
        )

        if not isinstance(
            raw_steps,
            list,
        ):
            raise PlanValidationError(
                "O campo 'steps' deve ser uma lista."
            )

        return cls(
            plan_id=_clean_text(
                data.get("plan_id"),
                field_name="plan_id",
            ),
            user_request=_clean_text(
                data.get("user_request"),
                field_name="user_request",
            ),
            summary=_clean_text(
                data.get("summary"),
                field_name="summary",
            ),
            steps=[
                PlanStep.from_dict(
                    item
                )
                for item in raw_steps
            ],
            status=PlanStatus(
                data.get(
                    "status",
                    PlanStatus.DRAFT.value,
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
            current_step_id=data.get(
                "current_step_id"
            ),
            error=data.get(
                "error"
            ),
            metadata=data.get(
                "metadata",
                {},
            ),
        )

    @classmethod
    def from_json(
        cls,
        text: str,
    ) -> TaskPlan:
        try:
            data = json.loads(
                text
            )

        except json.JSONDecodeError as error:
            raise PlanValidationError(
                "JSON de plano inválido em "
                f"linha {error.lineno}, coluna {error.colno}: "
                f"{error.msg}"
            ) from error

        return cls.from_dict(
            data
        )


class ChatProvider(Protocol):
    def chat(
        self,
        messages: list[dict[str, str]],
    ) -> str:
        """Retorna uma resposta textual do modelo."""


PLANNING_SYSTEM_PROMPT = """
Você é o planejador de tarefas do Alfred.

Transforme o pedido do usuário em um plano pequeno, seguro e executável.

Responda somente com um objeto JSON válido, sem Markdown e sem texto extra.

Formato obrigatório:

{
  "summary": "resumo curto do plano",
  "steps": [
    {
      "step_id": "step_1",
      "title": "descrição objetiva",
      "action": "nome da ação permitida",
      "arguments": {},
      "agent": "nome do agente",
      "dependencies": [],
      "risk_level": "low",
      "requires_confirmation": false,
      "max_attempts": 1
    }
  ]
}

Regras:
- Use apenas as ações e agentes fornecidos no pedido.
- Crie no máximo o número de etapas permitido.
- Cada etapa deve realizar uma única ação.
- Dependências devem referenciar etapas anteriores.
- Não crie ciclos.
- Não invente arquivos, caminhos, resultados ou credenciais.
- Quando faltar informação obrigatória, crie uma etapa de esclarecimento
  usando a ação "request_clarification", se ela estiver permitida.
- Ações que executem código, comandos, alterem arquivos, removam dados,
  modifiquem configurações ou controlem aplicativos devem exigir confirmação.
- Risco alto ou crítico sempre exige confirmação.
- Prefira ferramentas específicas a comandos genéricos.
- Não inclua uma etapa dizendo que algo já foi executado.
""".strip()


class TaskPlanner:
    """
    Converte uma solicitação em um TaskPlan validado.

    O planejador somente produz o plano. Ele não executa etapas, não chama
    ferramentas e não concede permissões.
    """

    def __init__(
        self,
        chat_provider: ChatProvider,
        *,
        allowed_actions: set[str],
        allowed_agents: set[str],
        max_steps: int = 12,
    ) -> None:
        if not allowed_actions:
            raise PlanningError(
                "allowed_actions não pode estar vazio."
            )

        if not allowed_agents:
            raise PlanningError(
                "allowed_agents não pode estar vazio."
            )

        if max_steps < 1:
            raise PlanningError(
                "max_steps deve ser maior ou igual a 1."
            )

        self.chat_provider = chat_provider
        self.allowed_actions = {
            _clean_text(
                action,
                field_name="allowed_action",
            )
            for action in allowed_actions
        }
        self.allowed_agents = {
            _clean_text(
                agent,
                field_name="allowed_agent",
            )
            for agent in allowed_agents
        }
        self.max_steps = max_steps

    @staticmethod
    def _extract_json_object(
        response: str,
    ) -> dict[str, Any]:
        cleaned = str(
            response
        ).strip()

        if cleaned.startswith("```"):
            cleaned = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned,
                flags=re.IGNORECASE,
            )

            cleaned = re.sub(
                r"\s*```$",
                "",
                cleaned,
            )

        try:
            parsed = json.loads(
                cleaned
            )

        except json.JSONDecodeError:
            match = re.search(
                r"\{.*\}",
                cleaned,
                flags=re.DOTALL,
            )

            if match is None:
                raise PlanningError(
                    "O modelo não retornou um objeto JSON válido."
                )

            try:
                parsed = json.loads(
                    match.group(0)
                )

            except json.JSONDecodeError as error:
                raise PlanningError(
                    "O modelo retornou JSON de plano inválido."
                ) from error

        if not isinstance(
            parsed,
            dict,
        ):
            raise PlanningError(
                "A resposta do planejador não é um objeto JSON."
            )

        return parsed

    def _validate_model_steps(
        self,
        raw_steps: Any,
    ) -> list[PlanStep]:
        if not isinstance(
            raw_steps,
            list,
        ):
            raise PlanValidationError(
                "O modelo não retornou uma lista de etapas."
            )

        if not raw_steps:
            raise PlanValidationError(
                "O modelo retornou um plano vazio."
            )

        if len(raw_steps) > self.max_steps:
            raise PlanValidationError(
                "O plano ultrapassa o limite de etapas."
            )

        steps: list[PlanStep] = []

        for index, raw_step in enumerate(
            raw_steps,
            start=1,
        ):
            if not isinstance(
                raw_step,
                dict,
            ):
                raise PlanValidationError(
                    f"A etapa {index} não é um objeto."
                )

            action = _clean_text(
                raw_step.get("action"),
                field_name="action",
            )

            agent = _clean_text(
                raw_step.get("agent"),
                field_name="agent",
            )

            if action not in self.allowed_actions:
                raise PlanValidationError(
                    f"A ação '{action}' não é permitida."
                )

            if agent not in self.allowed_agents:
                raise PlanValidationError(
                    f"O agente '{agent}' não é permitido."
                )

            step = PlanStep.from_dict(
                {
                    **raw_step,
                    "step_id": raw_step.get(
                        "step_id",
                        f"step_{index}",
                    ),
                    "status": StepStatus.PENDING.value,
                    "attempts": 0,
                    "result": None,
                    "error": None,
                    "started_at": None,
                    "finished_at": None,
                }
            )

            steps.append(
                step
            )

        return steps

    def create_plan(
        self,
        user_request: str,
        *,
        context: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TaskPlan:
        user_request = _clean_text(
            user_request,
            field_name="user_request",
        )

        context_text = (
            context.strip()
            if context is not None
            and context.strip()
            else "(sem contexto adicional)"
        )

        available_actions = ", ".join(
            sorted(
                self.allowed_actions
            )
        )

        available_agents = ", ".join(
            sorted(
                self.allowed_agents
            )
        )

        messages = [
            {
                "role": "system",
                "content": PLANNING_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Pedido:\n{user_request}\n\n"
                    f"Contexto:\n{context_text}\n\n"
                    f"Ações permitidas:\n{available_actions}\n\n"
                    f"Agentes permitidos:\n{available_agents}\n\n"
                    f"Máximo de etapas: {self.max_steps}"
                ),
            },
        ]

        response = self.chat_provider.chat(
            messages
        )

        data = self._extract_json_object(
            response
        )

        summary = _clean_text(
            data.get("summary"),
            field_name="summary",
        )

        steps = self._validate_model_steps(
            data.get("steps")
        )

        plan = TaskPlan(
            plan_id=uuid.uuid4().hex,
            user_request=user_request,
            summary=summary,
            steps=steps,
            status=PlanStatus.READY,
            metadata=(
                _json_safe_copy(
                    metadata
                )
                if metadata is not None
                else {}
            ),
        )

        plan.validate()

        return plan