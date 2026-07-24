from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol, Sequence


class AutomationAgentError(RuntimeError):
    """Erro ao coordenar uma tarefa pelo agente de automação."""


class AutomationRuntime(Protocol):
    """Contrato mínimo esperado do CoreRuntime."""

    def status_report(self) -> str:
        """Retorna o estado geral do Core."""

    def plan_and_create_task(
        self,
        user_request: str,
        *,
        context: str | None = None,
    ) -> tuple[Any, Any]:
        """Planeja e persiste uma tarefa."""

    def load_task(
        self,
        task_id: str,
    ) -> Any:
        """Carrega o estado persistido de uma tarefa."""

    def run_until_blocked(
        self,
        task_id: str,
    ) -> Any:
        """Executa etapas permitidas até concluir ou encontrar bloqueio."""

    def execute_next(
        self,
        task_id: str,
    ) -> Any:
        """Executa somente a próxima etapa disponível."""

    def approve_task(
        self,
        task_id: str,
    ) -> Any:
        """Aprova a confirmação pendente de uma tarefa."""

    def deny_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> Any:
        """Nega a confirmação pendente de uma tarefa."""

    def pause_task(
        self,
        task_id: str,
    ) -> Any:
        """Pausa uma tarefa."""

    def resume_task(
        self,
        task_id: str,
    ) -> Any:
        """Retoma uma tarefa pausada."""

    def cancel_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> Any:
        """Cancela uma tarefa."""

    def recover_task(
        self,
        task_id: str,
    ) -> Any:
        """Recupera com segurança uma tarefa interrompida."""

    def list_tasks(
        self,
    ) -> Sequence[Any]:
        """Lista tarefas persistidas."""


@dataclass(frozen=True, slots=True)
class AutomationResult:
    action: str
    task_id: str | None
    status: str
    report: str
    requires_confirmation: bool
    terminal: bool

    def format_report(self) -> str:
        task_text = (
            self.task_id
            if self.task_id is not None
            else "(não se aplica)"
        )

        return (
            f"Ação: {self.action}\n"
            f"Tarefa: {task_text}\n"
            f"Status: {self.status}\n"
            "Aguardando autorização: "
            f"{'sim' if self.requires_confirmation else 'não'}\n"
            f"Estado terminal: {'sim' if self.terminal else 'não'}\n\n"
            f"{self.report}"
        )


@dataclass(frozen=True, slots=True)
class AutomationTaskSummary:
    task_id: str
    status: str
    summary: str
    updated_at: str

    def format_report(self) -> str:
        return (
            f"- {self.task_id}: "
            f"status={self.status}; "
            f"resumo={self.summary}; "
            f"atualizado={self.updated_at}"
        )


class AutomationAgent:
    """
    Coordena automações usando exclusivamente o CoreRuntime.

    O agente não executa comandos diretamente, não registra ferramentas e
    nunca contorna confirmações. Toda ação passa pelo planejador, pelo gerenciador
    de permissões, pelo executor e pela persistência já existentes no Core.
    """

    _CONFIRMATION_STATUSES = {
        "awaiting_approval",
        "awaiting_confirmation",
        "blocked_confirmation",
        "confirmation_required",
        "pending_approval",
        "pending_confirmation",
        "requires_confirmation",
        "waiting_approval",
        "waiting_confirmation",
    }

    _TERMINAL_STATUSES = {
        "cancelled",
        "canceled",
        "completed",
        "denied",
        "failed",
        "rejected",
        "succeeded",
        "success",
    }

    def __init__(
        self,
        runtime: AutomationRuntime,
    ) -> None:
        self.runtime = runtime

    def status(self) -> str:
        try:
            core_status = self._clean_report(
                self.runtime.status_report()
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível consultar o Core: {error}"
            ) from error

        return (
            "Agente de automação disponível.\n"
            "Capacidades:\n"
            "- transformar pedidos em tarefas persistidas;\n"
            "- executar etapas permitidas até encontrar bloqueio;\n"
            "- pausar, retomar, cancelar e recuperar tarefas;\n"
            "- encaminhar aprovações e recusas explícitas;\n"
            "- consultar tarefas e progresso.\n\n"
            "Segurança:\n"
            "- usa somente ferramentas registradas no Core;\n"
            "- não aprova ações automaticamente;\n"
            "- não contorna permissões ou confirmações;\n"
            "- interrompe a execução quando o Core exigir autorização.\n\n"
            f"Estado atual do Core:\n{core_status}"
        )

    @staticmethod
    def _clean_text(
        value: str,
        *,
        field_name: str,
    ) -> str:
        text = str(value).strip()

        if not text:
            raise AutomationAgentError(
                f"O campo '{field_name}' não pode estar vazio."
            )

        if "\x00" in text:
            raise AutomationAgentError(
                f"O campo '{field_name}' contém caractere inválido."
            )

        return text

    @classmethod
    def _clean_optional_text(
        cls,
        value: str | None,
        *,
        field_name: str,
    ) -> str | None:
        if value is None:
            return None

        return cls._clean_text(
            value,
            field_name=field_name,
        )

    @staticmethod
    def _clean_report(
        report: Any,
    ) -> str:
        text = str(report).strip()

        if not text:
            raise AutomationAgentError(
                "O Core retornou um relatório vazio."
            )

        return text

    @staticmethod
    def _attribute_value(
        value: Any,
        name: str,
    ) -> Any:
        candidate = getattr(
            value,
            name,
            None,
        )

        if callable(candidate):
            try:
                return candidate()
            except TypeError:
                return None

        return candidate

    @classmethod
    def _task_id(
        cls,
        value: Any,
    ) -> str | None:
        for candidate in (
            value,
            cls._attribute_value(value, "state"),
            cls._attribute_value(value, "task"),
        ):
            if candidate is None:
                continue

            task_id = cls._attribute_value(
                candidate,
                "task_id",
            )

            if task_id is None:
                continue

            text = str(task_id).strip()

            if text:
                return text

        return None

    @classmethod
    def _status(
        cls,
        value: Any,
        *,
        default: str = "unknown",
    ) -> str:
        for candidate in (
            value,
            cls._attribute_value(value, "state"),
            cls._attribute_value(value, "task"),
        ):
            if candidate is None:
                continue

            status = cls._attribute_value(
                candidate,
                "status",
            )

            if status is None:
                continue

            enum_value = getattr(
                status,
                "value",
                status,
            )

            text = str(enum_value).strip().casefold()

            if text:
                return text

        return default

    @classmethod
    def _boolean_attribute(
        cls,
        value: Any,
        names: tuple[str, ...],
    ) -> bool | None:
        for candidate in (
            value,
            cls._attribute_value(value, "state"),
            cls._attribute_value(value, "task"),
        ):
            if candidate is None:
                continue

            for name in names:
                result = cls._attribute_value(
                    candidate,
                    name,
                )

                if isinstance(result, bool):
                    return result

        return None

    @classmethod
    def _requires_confirmation(
        cls,
        value: Any,
        status: str,
    ) -> bool:
        explicit = cls._boolean_attribute(
            value,
            (
                "requires_approval",
                "requires_confirmation",
                "waiting_for_approval",
                "waiting_for_confirmation",
            ),
        )

        if explicit is not None:
            return explicit

        return status in cls._CONFIRMATION_STATUSES

    @classmethod
    def _terminal(
        cls,
        value: Any,
        status: str,
    ) -> bool:
        explicit = cls._boolean_attribute(
            value,
            (
                "completed",
                "is_terminal",
                "terminal",
            ),
        )

        if explicit is not None:
            return explicit

        return status in cls._TERMINAL_STATUSES

    @classmethod
    def _format_value(
        cls,
        value: Any,
    ) -> str:
        if value is None:
            return "(sem resultado)"

        formatter = getattr(
            value,
            "format_report",
            None,
        )

        if callable(formatter):
            try:
                return cls._clean_report(
                    formatter()
                )

            except Exception as error:
                raise AutomationAgentError(
                    "O Core retornou um relatório inválido: "
                    f"{error}"
                ) from error

        serializer = getattr(
            value,
            "to_dict",
            None,
        )

        if callable(serializer):
            try:
                payload = serializer()

            except Exception as error:
                raise AutomationAgentError(
                    "O Core não conseguiu serializar o resultado: "
                    f"{error}"
                ) from error

            return json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

        return cls._clean_report(
            value
        )

    @classmethod
    def _result(
        cls,
        *,
        action: str,
        value: Any,
        task_id: str | None = None,
        extra_report: str | None = None,
    ) -> AutomationResult:
        resolved_task_id = (
            task_id
            or cls._task_id(value)
        )

        status = cls._status(
            value
        )

        report = cls._format_value(
            value
        )

        if extra_report:
            report = (
                f"{extra_report.strip()}\n\n"
                f"{report}"
            )

        return AutomationResult(
            action=action,
            task_id=resolved_task_id,
            status=status,
            report=report,
            requires_confirmation=(
                cls._requires_confirmation(
                    value,
                    status,
                )
            ),
            terminal=cls._terminal(
                value,
                status,
            ),
        )

    def create_task(
        self,
        user_request: str,
        *,
        context: str | None = None,
        execute_until_blocked: bool = False,
    ) -> AutomationResult:
        user_request = self._clean_text(
            user_request,
            field_name="user_request",
        )

        context = self._clean_optional_text(
            context,
            field_name="context",
        )

        try:
            plan, outcome = (
                self.runtime.plan_and_create_task(
                    user_request,
                    context=context,
                )
            )

            task_id = self._task_id(
                outcome
            )

            if task_id is None:
                raise AutomationAgentError(
                    "O Core criou a tarefa sem retornar um identificador."
                )

            plan_report = self._format_value(
                plan
            )

            if not execute_until_blocked:
                return self._result(
                    action="create_task",
                    value=outcome,
                    task_id=task_id,
                    extra_report=(
                        f"Plano criado:\n{plan_report}"
                    ),
                )

            execution = self.runtime.run_until_blocked(
                task_id
            )

            return self._result(
                action="create_and_execute",
                value=execution,
                task_id=task_id,
                extra_report=(
                    f"Plano criado:\n{plan_report}"
                ),
            )

        except AutomationAgentError:
            raise

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível criar a automação: {error}"
            ) from error

    def task_status(
        self,
        task_id: str,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        try:
            state = self.runtime.load_task(
                task_id
            )

            return self._result(
                action="task_status",
                value=state,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível consultar a tarefa: {error}"
            ) from error

    def execute_task(
        self,
        task_id: str,
        *,
        until_blocked: bool = True,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        try:
            value = (
                self.runtime.run_until_blocked(
                    task_id
                )
                if until_blocked
                else self.runtime.execute_next(
                    task_id
                )
            )

            return self._result(
                action=(
                    "execute_until_blocked"
                    if until_blocked
                    else "execute_next"
                ),
                value=value,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível executar a tarefa: {error}"
            ) from error

    def approve_task(
        self,
        task_id: str,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        try:
            value = self.runtime.approve_task(
                task_id
            )

            return self._result(
                action="approve_task",
                value=value,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível aprovar a tarefa: {error}"
            ) from error

    def deny_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        reason = self._clean_text(
            reason,
            field_name="reason",
        )

        try:
            value = self.runtime.deny_task(
                task_id,
                reason=reason,
            )

            return self._result(
                action="deny_task",
                value=value,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível negar a tarefa: {error}"
            ) from error

    def pause_task(
        self,
        task_id: str,
    ) -> AutomationResult:
        return self._simple_task_action(
            action="pause_task",
            task_id=task_id,
            callback=self.runtime.pause_task,
        )

    def resume_task(
        self,
        task_id: str,
    ) -> AutomationResult:
        return self._simple_task_action(
            action="resume_task",
            task_id=task_id,
            callback=self.runtime.resume_task,
        )

    def recover_task(
        self,
        task_id: str,
    ) -> AutomationResult:
        return self._simple_task_action(
            action="recover_task",
            task_id=task_id,
            callback=self.runtime.recover_task,
        )

    def _simple_task_action(
        self,
        *,
        action: str,
        task_id: str,
        callback: Any,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        try:
            value = callback(
                task_id
            )

            return self._result(
                action=action,
                value=value,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível executar '{action}': {error}"
            ) from error

    def cancel_task(
        self,
        task_id: str,
        *,
        reason: str,
    ) -> AutomationResult:
        task_id = self._clean_text(
            task_id,
            field_name="task_id",
        )

        reason = self._clean_text(
            reason,
            field_name="reason",
        )

        try:
            value = self.runtime.cancel_task(
                task_id,
                reason=reason,
            )

            return self._result(
                action="cancel_task",
                value=value,
                task_id=task_id,
            )

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível cancelar a tarefa: {error}"
            ) from error

    @classmethod
    def _task_summary(
        cls,
        value: Any,
    ) -> AutomationTaskSummary:
        task_id = cls._task_id(
            value
        )

        if task_id is None:
            raise AutomationAgentError(
                "Uma tarefa persistida não possui identificador."
            )

        status = cls._status(
            value
        )

        summary = cls._attribute_value(
            value,
            "summary",
        )

        updated_at = cls._attribute_value(
            value,
            "updated_at",
        )

        return AutomationTaskSummary(
            task_id=task_id,
            status=status,
            summary=(
                str(summary).strip()
                if summary is not None
                else "(sem resumo)"
            ),
            updated_at=(
                str(updated_at).strip()
                if updated_at is not None
                else "(sem data)"
            ),
        )

    def list_tasks(
        self,
    ) -> tuple[AutomationTaskSummary, ...]:
        try:
            tasks = tuple(
                self.runtime.list_tasks()
            )

            return tuple(
                self._task_summary(
                    task
                )
                for task in tasks
            )

        except AutomationAgentError:
            raise

        except Exception as error:
            raise AutomationAgentError(
                f"Não foi possível listar as tarefas: {error}"
            ) from error

    def list_tasks_report(
        self,
    ) -> str:
        tasks = self.list_tasks()

        if not tasks:
            return "Nenhuma tarefa persistida."

        return "\n".join(
            task.format_report()
            for task in tasks
        )