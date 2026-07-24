from __future__ import annotations

import asyncio
import logging
import os
import re
import time
import unicodedata
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, TypeVar

from app.config import Settings
from core.orchestrator import AlfredOrchestrator
from modes import OperationModeError
from tools.processes import (
    ProcessConfirmationRequired,
    ProcessError,
    ProcessInformation,
    ProcessListing,
    ProcessMonitorResult,
    ProcessTerminationResult,
)
from api.errors import APIError
from api.events import EventBus
from api.runtime_settings import RuntimeSettingsStore


logger = logging.getLogger("alfred.api.service")
T = TypeVar("T")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AlfredAPIService:
    """Camada assíncrona e serializada sobre o AlfredOrchestrator."""

    def __init__(
        self,
        settings: Settings,
        event_bus: EventBus,
        *,
        orchestrator: AlfredOrchestrator | None = None,
    ) -> None:
        self.settings = settings
        self.event_bus = event_bus
        self.orchestrator = orchestrator or AlfredOrchestrator(settings)
        self.started_at = _utc_now()
        self._started_monotonic = time.monotonic()
        self._lock = asyncio.Lock()
        self._closed = False
        self._pending_process_authorizations: dict[str, dict[str, Any]] = {}
        self._last_application_close: dict[str, Any] | None = None
        self.runtime_settings_store = RuntimeSettingsStore(
            self.settings.data_dir / "runtime_settings.json"
        )
        self._apply_persisted_runtime_settings()


    def _apply_persisted_runtime_settings(self) -> None:
        provider_order = self.runtime_settings_store.provider_order()
        if provider_order is not None:
            try:
                self.orchestrator.provider_manager.set_preferred_order(provider_order)
            except Exception:
                logger.warning(
                    "Não foi possível aplicar a ordem persistida de provedores.",
                    exc_info=True,
                )

        mode_preference = self.runtime_settings_store.mode_preference()
        if mode_preference is not None:
            try:
                self.orchestrator.set_operation_mode(mode_preference)
            except Exception:
                logger.warning(
                    "Não foi possível aplicar o modo persistido.",
                    exc_info=True,
                )

    def _find_task_for_permission_request(self, permission_request_id: str) -> str | None:
        summaries = self.orchestrator.core_runtime.list_tasks(limit=500, offset=0)
        for summary in summaries:
            state = self.orchestrator.core_runtime.load_task(summary.task_id)
            if state.pending_permission_request_id == permission_request_id:
                return state.task_id
        return None

    @staticmethod
    def _redact_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
        secret_markers = {
            "token", "secret", "password", "senha", "api_key", "key",
            "code", "command", "value", "content",
        }
        result: dict[str, Any] = {}
        for key, value in arguments.items():
            if str(key).casefold() in secret_markers:
                result[str(key)] = "[REDACTED]"
            else:
                result[str(key)] = value
        return result

    @staticmethod
    def _normalize_conversation_text(value: str) -> str:
        normalized = unicodedata.normalize("NFKD", str(value or ""))
        normalized = "".join(
            character
            for character in normalized
            if not unicodedata.combining(character)
        )
        normalized = normalized.casefold()
        normalized = re.sub(r"[^\w\s]", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @classmethod
    def _natural_authorization(cls, message: str) -> str | None:
        normalized = cls._normalize_conversation_text(message)
        denial_patterns = (
            r"\bnao\b",
            r"\bcancelar\b",
            r"\bcancela\b",
            r"\bdeixa (?:pra|para) la\b",
        )
        approval_patterns = (
            r"\bautorizo\b",
            r"\bconfirmo\b",
            r"\bpode abrir\b",
            r"\bpode fechar\b",
            r"\bpode encerrar\b",
            r"\bpode continuar\b",
            r"\bpode fazer\b",
            r"\bfaca isso\b",
            r"\btudo bem\b",
        )
        if any(
            re.search(pattern, normalized)
            for pattern in denial_patterns
        ):
            return "CANCELAR"
        if normalized == "sim" or any(
            re.search(pattern, normalized)
            for pattern in approval_patterns
        ):
            return "AUTORIZAR"
        return None

    @classmethod
    def _terminal_open_request(
        cls,
        message: str,
    ) -> tuple[str, str] | None:
        normalized = cls._normalize_conversation_text(message)
        open_phrases = (
            "abra",
            "abre",
            "abrir",
            "inicie",
            "iniciar",
        )
        if not any(
            re.search(rf"\b{phrase}\b", normalized)
            for phrase in open_phrases
        ):
            return None

        targets: list[tuple[str, str, str]] = []
        if re.search(r"\bcmd\b|\bprompt de comando\b", normalized):
            targets.append(
                (
                    "CMD",
                    "Start-Process -FilePath $env:ComSpec",
                    "Abrir o Prompt de Comando exige autorização explícita.",
                )
            )
        if re.search(r"\bpowershell\b|\bpower shell\b|\bpwsh\b", normalized):
            targets.append(
                (
                    "PowerShell",
                    "Start-Process -FilePath (Get-Command powershell.exe).Source",
                    "Abrir o PowerShell exige autorização explícita.",
                )
            )
        if len(targets) != 1:
            return None

        name, command, reason = targets[0]
        return command, f"{reason} Aplicativo solicitado: {name}."

    @classmethod
    def _application_close_request(
        cls,
        message: str,
    ) -> tuple[str, tuple[str, ...]] | None:
        normalized = cls._normalize_conversation_text(message)
        match = re.search(
            r"\b(?:feche|fecha|fechar|feixe|feiche|fexe|"
            r"encerre|encerra|encerrar)\b"
            r"\s+(?:(?:o|a|os|as)\s+)?(.+)$",
            normalized,
        )
        if match is None:
            return None

        target = match.group(1).strip()
        target = re.sub(
            r"\s+(?:por favor|para mim|pra mim|aqui|agora)$",
            "",
            target,
        ).strip()
        target = re.sub(
            r"^(?:aplicativo|aplicacao|programa|navegador)\s+",
            "",
            target,
        ).strip()
        if not target or len(target) > 80:
            return None

        aliases: dict[str, tuple[str, tuple[str, ...]]] = {
            "calculadora": ("a Calculadora", ("calculatorapp", "calculator")),
            "chrome": ("o Chrome", ("chrome",)),
            "cmd": ("o CMD", ("cmd",)),
            "discord": ("o Discord", ("discord",)),
            "edge": ("o Edge", ("msedge",)),
            "excel": ("o Excel", ("excel",)),
            "explorador de arquivos": ("o Explorador de Arquivos", ("explorer",)),
            "firefox": ("o Firefox", ("firefox",)),
            "google chrome": ("o Chrome", ("chrome",)),
            "notepad": ("o Bloco de Notas", ("notepad",)),
            "bloco de notas": ("o Bloco de Notas", ("notepad",)),
            "power shell": ("o PowerShell", ("powershell", "pwsh")),
            "powershell": ("o PowerShell", ("powershell", "pwsh")),
            "powerpoint": ("o PowerPoint", ("powerpnt",)),
            "prompt de comando": ("o CMD", ("cmd",)),
            "pwsh": ("o PowerShell", ("powershell", "pwsh")),
            "spotify": ("o Spotify", ("spotify",)),
            "steam": ("a Steam", ("steam",)),
            "telegram": ("o Telegram", ("telegram",)),
            "teams": ("o Teams", ("teams", "ms-teams")),
            "visual studio code": ("o Visual Studio Code", ("code",)),
            "vs code": ("o Visual Studio Code", ("code",)),
            "vscode": ("o Visual Studio Code", ("code",)),
            "whatsapp": ("o WhatsApp", ("whatsapp",)),
            "word": ("o Word", ("winword",)),
        }
        if target in aliases:
            return aliases[target]

        process_key = re.sub(r"[\s._-]+", "", target)
        if not process_key:
            return None
        return target, (process_key,)

    @classmethod
    def _application_close_retry(cls, message: str) -> bool:
        normalized = cls._normalize_conversation_text(message)
        patterns = (
            r"\b(?:ele|ela|isso)?\s*(?:ainda )?continua "
            r"(?:aberto|aberta|rodando|executando)\b",
            r"\b(?:ele|ela) (?:ainda )?esta (?:aberto|aberta)\b",
            r"\bnao fechou\b",
            r"\bnao encerrou\b",
            r"\btente (?:fechar )?(?:de novo|novamente)\b",
            r"\btenta (?:fechar )?(?:de novo|novamente)\b",
        )
        return any(
            re.search(pattern, normalized)
            for pattern in patterns
        )

    @classmethod
    def _process_name_key(cls, value: str) -> str:
        normalized = cls._normalize_conversation_text(value)
        normalized = re.sub(r"\s+exe$", "", normalized)
        return re.sub(r"[\s._-]+", "", normalized)

    async def _request_application_close(
        self,
        application_name: str,
        process_names: tuple[str, ...],
        *,
        request_id: str,
    ) -> str:
        self._last_application_close = {
            "application_name": application_name,
            "process_names": process_names,
        }

        def operation() -> dict[str, Any] | None:
            found: dict[int, ProcessInformation] = {}
            expected_names = {
                self._process_name_key(name)
                for name in process_names
            }
            for process_name in process_names:
                listing = self.orchestrator.processes.list_processes(
                    query=process_name,
                    sort_by="pid",
                    descending=False,
                    limit=250,
                    sample_seconds=0,
                )
                for process in listing.processes:
                    if self._process_name_key(process.name) in expected_names:
                        found[process.process_id] = process

            if not found:
                return None

            processes: list[dict[str, Any]] = []
            for process in sorted(
                found.values(),
                key=lambda item: item.process_id,
            ):
                try:
                    self.orchestrator.processes.terminate_process(
                        process.process_id,
                        confirmed=False,
                        force=False,
                        expected_create_time=process.create_time,
                    )
                except ProcessConfirmationRequired as error:
                    processes.append(
                        {
                            "process_id": error.process_id,
                            "process_name": error.process_name,
                            "force": False,
                            "expected_create_time": error.expected_create_time,
                        }
                    )

            if not processes:
                return None

            authorization_id = "process:" + uuid.uuid4().hex
            authorization = {
                "authorization_id": authorization_id,
                "kind": "process",
                "status": "pending",
                "risk_level": "high",
                "action": "application_close",
                "agent": "core",
                "reason": (
                    f"Fechar {application_name} exige autorização explícita."
                ),
                "created_at": _utc_now(),
                "expires_at": None,
                "arguments": {
                    "application_name": application_name,
                    "processes": processes,
                },
            }
            self._pending_process_authorizations[authorization_id] = authorization
            return authorization

        authorization = await self._call(operation)
        if authorization is None:
            return f"Não encontrei {application_name} aberto."

        arguments = authorization["arguments"]
        processes = arguments["processes"]
        await self.event_bus.publish(
            "authorization.requested",
            request_id=request_id,
            data={
                "authorization_id": authorization["authorization_id"],
                "kind": "process",
                "action": "application_close",
                "application_name": application_name,
                "process_count": len(processes),
                "risk_level": "high",
            },
        )
        return f"Encontrei {application_name} aberto. Posso fechar?"

    def _latest_process_authorization(self) -> tuple[str, dict[str, Any]] | None:
        pending_authorizations = getattr(
            self,
            "_pending_process_authorizations",
            {},
        )
        if not pending_authorizations:
            return None
        authorization_id = next(reversed(pending_authorizations))
        return (
            authorization_id,
            pending_authorizations[authorization_id],
        )

    @property
    def ready(self) -> bool:
        return not self._closed

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.ready else "stopping",
            "app_name": self.settings.app_name,
            "model": self.settings.model_name,
            "started_at": self.started_at,
            "uptime_seconds": max(0.0, time.monotonic() - self._started_monotonic),
        }

    async def _call(
        self,
        function: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        if self._closed:
            raise APIError(
                "O serviço da API está encerrando.",
                code="service_unavailable",
                status_code=503,
            )

        try:
            async with self._lock:
                return await asyncio.to_thread(function, *args, **kwargs)
        except APIError:
            raise
        except ProcessError as error:
            message = str(error)
            normalized = message.casefold()

            if "não existe processo" in normalized:
                code = "process_not_found"
                status_code = 404
            elif (
                "processo protegido" in normalized
                or "processo crítico" in normalized
                or "próprio alfred" in normalized
                or "cadeia de processos" in normalized
            ):
                code = "process_protected"
                status_code = 403
            else:
                code = "process_operation_failed"
                status_code = 400

            raise APIError(
                message,
                code=code,
                status_code=status_code,
            ) from error
        except OperationModeError as error:
            raise APIError(
                str(error),
                code="operation_mode_blocked",
                status_code=409,
            ) from error
        except (ValueError, TypeError) as error:
            raise APIError(
                str(error),
                code="invalid_operation",
                status_code=400,
            ) from error
        except PermissionError as error:
            raise APIError(
                str(error),
                code="permission_denied",
                status_code=403,
            ) from error
        except Exception as error:
            if error.__class__.__name__ == "TaskNotFoundError":
                raise APIError(
                    str(error),
                    code="task_not_found",
                    status_code=404,
                ) from error

            logger.exception("Falha ao executar operação do Alfred.", exc_info=error)
            raise APIError(
                "A operação falhou dentro do Alfred.",
                code="alfred_operation_failed",
                status_code=500,
            ) from error

    async def ask(self, message: str, *, request_id: str) -> str:
        orchestrator_pending_before = self.orchestrator.pending_action is not None
        process_pending_before = self._latest_process_authorization()
        pending_before = (
            orchestrator_pending_before
            or process_pending_before is not None
        )
        await self.event_bus.publish(
            "chat.started",
            request_id=request_id,
            data={"message_length": len(message)},
        )
        try:
            routed_message = self._natural_authorization(message) if pending_before else None
            terminal_request = (
                self._terminal_open_request(message)
                if not pending_before
                else None
            )
            close_request = (
                self._application_close_request(message)
                if not pending_before
                else None
            )
            close_retry = (
                self._application_close_retry(message)
                if not pending_before
                else False
            )
            if close_request is None and close_retry:
                last_close = getattr(
                    self,
                    "_last_application_close",
                    None,
                )
                if isinstance(last_close, dict):
                    application_name = str(
                        last_close.get("application_name") or ""
                    )
                    process_names = last_close.get("process_names")
                    if (
                        application_name
                        and isinstance(process_names, tuple)
                        and process_names
                    ):
                        close_request = (
                            application_name,
                            process_names,
                        )
            if process_pending_before is not None and routed_message is not None:
                authorization_id, pending = process_pending_before
                application_name = str(
                    pending.get("arguments", {}).get(
                        "application_name",
                        "o aplicativo",
                    )
                )
                if routed_message == "AUTORIZAR":
                    try:
                        approval = await self.approve_authorization(
                            authorization_id,
                            approved_by="conversation",
                            ttl_seconds=None,
                            request_id=request_id,
                        )
                    except APIError as error:
                        if not error.code.startswith("process_"):
                            raise
                        self._pending_process_authorizations.pop(
                            authorization_id,
                            None,
                        )
                        response = (
                            f"Não consegui fechar {application_name}. "
                            "O processo pode ter mudado ou recusado "
                            "o encerramento."
                        )
                    else:
                        results = approval.get("results")
                        if not isinstance(results, list):
                            result = approval.get("result")
                            results = [result] if isinstance(result, dict) else []
                        terminated = bool(results) and all(
                            isinstance(item, dict)
                            and item.get("terminated") is True
                            for item in results
                        )
                        if terminated:
                            response = f"Fechei {application_name}."
                        else:
                            response = (
                                f"Não consegui confirmar se "
                                f"{application_name} foi fechado."
                            )
                else:
                    await self.deny_authorization(
                        authorization_id,
                        reason="Cancelado durante a conversa.",
                        request_id=request_id,
                    )
                    response = f"Tudo bem, não vou fechar {application_name}."
            elif terminal_request is not None:
                command, reason = terminal_request
                response = await self._call(
                    self.orchestrator._set_pending_action,
                    "run_command",
                    {"command": command},
                    reason,
                )
            elif close_request is not None:
                application_name, process_names = close_request
                try:
                    response = await self._request_application_close(
                        application_name,
                        process_names,
                        request_id=request_id,
                    )
                except APIError as error:
                    if error.code != "process_protected":
                        raise
                    response = (
                        f"Não posso fechar {application_name}, "
                        "porque esse processo é protegido pelo sistema."
                    )
            elif close_retry:
                response = (
                    "Qual aplicativo continua aberto? "
                    "Diga o nome para eu verificar."
                )
            else:
                response = await self._call(
                    self.orchestrator.ask,
                    routed_message or message,
                )
        except Exception:
            await self.event_bus.publish(
                "chat.failed",
                request_id=request_id,
                data={},
            )
            raise

        provider_route: str | None = None
        last_response = self.orchestrator.llm.last_response
        if last_response is not None:
            selected = last_response.route.selected
            provider_route = f"{selected.provider}/{selected.model}"

        orchestrator_pending_after = self.orchestrator.pending_action is not None
        if orchestrator_pending_after and not orchestrator_pending_before:
            pending = dict(self.orchestrator.pending_action or {})
            await self.event_bus.publish(
                "authorization.requested",
                request_id=request_id,
                data={
                    "authorization_id": "orchestrator:pending",
                    "kind": "orchestrator",
                    "action": pending.get("action"),
                    "risk_level": "high",
                },
            )
        elif orchestrator_pending_before and not orchestrator_pending_after:
            await self.event_bus.publish(
                "authorization.resolved",
                request_id=request_id,
                data={"authorization_id": "orchestrator:pending"},
            )

        await self.event_bus.publish(
            "chat.completed",
            request_id=request_id,
            data={
                "response_length": len(response),
                "provider_route": provider_route,
            },
        )
        return response

    async def memory_messages(self, *, limit: int) -> list[dict[str, str]]:
        messages = await self._call(
            self.orchestrator.store.get_recent_messages,
            limit,
        )
        return [
            {
                "role": str(message["role"]),
                "content": str(message["content"]),
            }
            for message in messages
        ]

    async def clear_memory(self, *, request_id: str) -> None:
        await self._call(self.orchestrator.clear_memory)
        await self.event_bus.publish(
            "memory.cleared",
            request_id=request_id,
            data={},
        )

    async def provider_status(self, *, force: bool) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            manager = self.orchestrator.provider_manager
            batch = manager.health_check_all(force=force)
            return {
                "providers": list(manager.names()),
                "preferred_order": list(manager.config.preferred_order),
                "health": batch.to_dict(),
                "last_route": self.orchestrator.last_llm_route(),
            }

        return await self._call(operation)

    async def list_tasks(
        self,
        *,
        statuses: tuple[str, ...] | None,
        limit: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        summaries = await self._call(
            self.orchestrator.core_runtime.list_tasks,
            statuses=statuses,
            limit=limit,
            offset=offset,
        )
        return [summary.to_dict() for summary in summaries]

    async def get_task(self, task_id: str) -> dict[str, Any]:
        state = await self._call(
            self.orchestrator.core_runtime.load_task,
            task_id,
        )
        return state.to_dict()

    async def create_task(
        self,
        user_request: str,
        *,
        context: str | None,
        request_id: str,
    ) -> dict[str, Any]:
        plan, outcome = await self._call(
            self.orchestrator.core_runtime.plan_and_create_task,
            user_request,
            context=context,
            metadata={"created_via": "api", "request_id": request_id},
        )
        data = {
            "task_id": outcome.task_id,
            "plan": plan.to_dict(),
            "outcome": outcome.to_dict(),
        }
        await self.event_bus.publish(
            "task.created",
            request_id=request_id,
            data={"task_id": outcome.task_id},
        )
        return data

    async def execute_task(
        self,
        task_id: str,
        *,
        until_blocked: bool,
        max_steps: int,
        request_id: str,
    ) -> dict[str, Any]:
        await self.event_bus.publish(
            "task.execution_started",
            request_id=request_id,
            data={"task_id": task_id, "until_blocked": until_blocked},
        )

        if until_blocked:
            batch = await self._call(
                self.orchestrator.core_runtime.run_until_blocked,
                task_id,
                max_steps=max_steps,
            )
            data = {
                "task_id": batch.task_id,
                "outcomes": [outcome.to_dict() for outcome in batch.outcomes],
            }
        else:
            outcome = await self._call(
                self.orchestrator.core_runtime.execute_next,
                task_id,
            )
            data = outcome.to_dict()

        await self.event_bus.publish(
            "task.execution_finished",
            request_id=request_id,
            data={"task_id": task_id, "result": data},
        )
        return data

    async def approve_task(
        self,
        task_id: str,
        *,
        approved_by: str,
        ttl_seconds: int | None,
        request_id: str,
    ) -> dict[str, Any]:
        outcome = await self._call(
            self.orchestrator.core_runtime.approve_task,
            task_id,
            approved_by=approved_by,
            ttl_seconds=ttl_seconds,
        )
        data = outcome.to_dict()
        await self.event_bus.publish(
            "task.approved",
            request_id=request_id,
            data={"task_id": task_id, "outcome": data},
        )
        return data

    async def deny_task(
        self,
        task_id: str,
        *,
        reason: str,
        request_id: str,
    ) -> dict[str, Any]:
        outcome = await self._call(
            self.orchestrator.core_runtime.deny_task,
            task_id,
            reason=reason,
        )
        data = outcome.to_dict()
        await self.event_bus.publish(
            "task.denied",
            request_id=request_id,
            data={"task_id": task_id, "outcome": data},
        )
        return data

    async def pause_task(self, task_id: str, *, request_id: str) -> dict[str, Any]:
        outcome = await self._call(
            self.orchestrator.core_runtime.pause_task,
            task_id,
        )
        data = outcome.to_dict()
        await self.event_bus.publish(
            "task.paused",
            request_id=request_id,
            data={"task_id": task_id, "outcome": data},
        )
        return data

    async def resume_task(self, task_id: str, *, request_id: str) -> dict[str, Any]:
        outcome = await self._call(
            self.orchestrator.core_runtime.resume_task,
            task_id,
        )
        data = outcome.to_dict()
        await self.event_bus.publish(
            "task.resumed",
            request_id=request_id,
            data={"task_id": task_id, "outcome": data},
        )
        return data

    async def cancel_task(
        self,
        task_id: str,
        *,
        reason: str,
        request_id: str,
    ) -> dict[str, Any]:
        outcome = await self._call(
            self.orchestrator.core_runtime.cancel_task,
            task_id,
            reason=reason,
        )
        data = outcome.to_dict()
        await self.event_bus.publish(
            "task.cancelled",
            request_id=request_id,
            data={"task_id": task_id, "outcome": data},
        )
        return data

    async def recover_task(self, task_id: str, *, request_id: str) -> dict[str, Any]:
        report = await self._call(
            self.orchestrator.core_runtime.recover_task,
            task_id,
        )
        data = report.to_dict()
        await self.event_bus.publish(
            "task.recovered",
            request_id=request_id,
            data={"task_id": task_id, "report": data},
        )
        return data


    @staticmethod
    def _process_information_data(
        information: ProcessInformation,
    ) -> dict[str, Any]:
        return {
            "process_id": information.process_id,
            "name": information.name,
            "username": information.username,
            "status": information.status,
            "cpu_percent": information.cpu_percent,
            "memory_bytes": information.memory_bytes,
            "memory_percent": information.memory_percent,
            "thread_count": information.thread_count,
            "create_time": information.create_time,
            "started_at": information.started_at,
            "executable": information.executable,
        }

    @classmethod
    def _process_listing_data(
        cls,
        listing: ProcessListing,
    ) -> dict[str, Any]:
        return {
            "processes": [
                cls._process_information_data(item)
                for item in listing.processes
            ],
            "count": len(listing.processes),
            "scanned_processes": listing.scanned_processes,
            "skipped_processes": listing.skipped_processes,
            "query": listing.query,
            "sort_by": listing.sort_by,
            "descending": listing.descending,
            "truncated": listing.truncated,
        }

    @staticmethod
    def _process_monitor_data(
        result: ProcessMonitorResult,
    ) -> dict[str, Any]:
        return {
            "process_id": result.process_id,
            "name": result.name,
            "duration_seconds": result.duration_seconds,
            "interval_seconds": result.interval_seconds,
            "samples": [
                {
                    "captured_at": sample.captured_at,
                    "cpu_percent": sample.cpu_percent,
                    "memory_bytes": sample.memory_bytes,
                    "memory_percent": sample.memory_percent,
                    "status": sample.status,
                }
                for sample in result.samples
            ],
            "ended_early": result.ended_early,
        }

    @staticmethod
    def _process_termination_data(
        result: ProcessTerminationResult,
    ) -> dict[str, Any]:
        return {
            "process_id": result.process_id,
            "name": result.name,
            "force": result.force,
            "terminated": result.terminated,
            "exit_code": result.exit_code,
        }

    async def process_status(self) -> dict[str, Any]:
        await self._call(self.orchestrator.processes.status)

        return {
            "available": True,
            "capabilities": [
                "list_processes",
                "process_information",
                "monitor_process",
                "terminate_process",
            ],
            "protections": [
                "critical_windows_processes",
                "alfred_process_chain",
                "explicit_authorization",
                "process_creation_time_validation",
            ],
        }

    async def list_processes(
        self,
        *,
        query: str | None,
        sort_by: str,
        descending: bool,
        limit: int,
        sample_seconds: float,
        request_id: str,
    ) -> dict[str, Any]:
        listing = await self._call(
            self.orchestrator.processes.list_processes,
            query=query,
            sort_by=sort_by,
            descending=descending,
            limit=limit,
            sample_seconds=sample_seconds,
        )
        data = self._process_listing_data(listing)

        await self.event_bus.publish(
            "process.listed",
            request_id=request_id,
            data={
                "count": data["count"],
                "scanned_processes": data["scanned_processes"],
                "query": data["query"],
                "sort_by": data["sort_by"],
            },
        )
        return data

    async def process_information(
        self,
        process_id: int,
        *,
        sample_seconds: float,
        request_id: str,
    ) -> dict[str, Any]:
        information = await self._call(
            self.orchestrator.processes.process_information,
            process_id,
            sample_seconds=sample_seconds,
        )
        data = self._process_information_data(information)

        await self.event_bus.publish(
            "process.information",
            request_id=request_id,
            data={
                "process_id": data["process_id"],
                "name": data["name"],
            },
        )
        return data

    async def monitor_process(
        self,
        process_id: int,
        *,
        duration_seconds: float,
        interval_seconds: float,
        request_id: str,
    ) -> dict[str, Any]:
        await self.event_bus.publish(
            "process.monitor_started",
            request_id=request_id,
            data={
                "process_id": process_id,
                "duration_seconds": duration_seconds,
                "interval_seconds": interval_seconds,
            },
        )

        try:
            result = await self._call(
                self.orchestrator.processes.monitor_process,
                process_id,
                duration_seconds=duration_seconds,
                interval_seconds=interval_seconds,
            )
        except Exception:
            await self.event_bus.publish(
                "process.monitor_failed",
                request_id=request_id,
                data={"process_id": process_id},
            )
            raise

        data = self._process_monitor_data(result)

        await self.event_bus.publish(
            "process.monitor_completed",
            request_id=request_id,
            data={
                "process_id": data["process_id"],
                "name": data["name"],
                "sample_count": len(data["samples"]),
                "ended_early": data["ended_early"],
            },
        )
        return data

    async def terminate_process(
        self,
        process_id: int,
        *,
        confirmed: bool,
        force: bool,
        expected_create_time: float | None,
        request_id: str,
    ) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            try:
                result = self.orchestrator.processes.terminate_process(
                    process_id,
                    confirmed=confirmed,
                    force=force,
                    expected_create_time=expected_create_time,
                )
            except ProcessConfirmationRequired as error:
                return {
                    "confirmation_required": True,
                    "process_id": error.process_id,
                    "process_name": error.process_name,
                    "reason": error.reason,
                    "expected_create_time": error.expected_create_time,
                }

            return self._process_termination_data(result)

        if confirmed:
            await self.event_bus.publish(
                "process.termination_started",
                request_id=request_id,
                data={
                    "process_id": process_id,
                    "force": force,
                },
            )

        try:
            data = await self._call(operation)
        except Exception:
            await self.event_bus.publish(
                "process.termination_failed",
                request_id=request_id,
                data={
                    "process_id": process_id,
                    "force": force,
                },
            )
            raise

        if data.get("confirmation_required") is True:
            authorization_id = "process:" + uuid.uuid4().hex
            authorization = {
                "authorization_id": authorization_id,
                "kind": "process",
                "status": "pending",
                "risk_level": "high",
                "action": "process_terminate",
                "agent": "core",
                "reason": data["reason"],
                "created_at": _utc_now(),
                "expires_at": None,
                "arguments": {
                    "process_id": data["process_id"],
                    "process_name": data["process_name"],
                    "force": force,
                    "expected_create_time": data["expected_create_time"],
                },
            }
            self._pending_process_authorizations[authorization_id] = authorization
            data["authorization_id"] = authorization_id
            await self.event_bus.publish(
                "authorization.requested",
                request_id=request_id,
                data={
                    "authorization_id": authorization_id,
                    "kind": "process",
                    "process_id": data["process_id"],
                    "process_name": data["process_name"],
                    "force": force,
                    "risk_level": "high",
                },
            )
            await self.event_bus.publish(
                "process.authorization_required",
                request_id=request_id,
                data={
                    "authorization_id": authorization_id,
                    "process_id": data["process_id"],
                    "process_name": data["process_name"],
                    "force": force,
                },
            )
            return data

        await self.event_bus.publish(
            "process.terminated",
            request_id=request_id,
            data={
                "process_id": data["process_id"],
                "name": data["name"],
                "force": data["force"],
                "terminated": data["terminated"],
                "exit_code": data["exit_code"],
            },
        )
        return data

    async def mode_status(
        self,
        *,
        force_check: bool,
        request_id: str,
    ) -> dict[str, Any]:
        data = await self._call(
            self.orchestrator.mode_status_data,
            force_check=force_check,
        )
        await self.event_bus.publish(
            "mode.status",
            request_id=request_id,
            data={
                "preference": data["preference"],
                "effective_mode": data["effective_mode"],
                "internet_state": data["internet"]["state"],
                "online_tools_available": data[
                    "online_tools_available"
                ],
            },
        )
        return data

    async def set_operation_mode(
        self,
        preference: str,
        *,
        request_id: str,
    ) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            self.orchestrator.set_operation_mode(
                preference
            )
            return self.orchestrator.mode_status_data(
                force_check=False
            )

        data = await self._call(operation)
        self.runtime_settings_store.update(mode_preference=preference)
        await self.event_bus.publish(
            "mode.changed",
            request_id=request_id,
            data={
                "preference": data["preference"],
                "effective_mode": data["effective_mode"],
                "internet_state": data["internet"]["state"],
                "online_tools_available": data[
                    "online_tools_available"
                ],
            },
        )
        return data

    async def privacy_check(
        self,
        text: str,
        *,
        online_action: str,
        confirmed_online: bool,
        contains_file_content: bool,
        contains_memory: bool,
        contains_personal_data: bool,
        force_connectivity_check: bool,
        request_id: str,
    ) -> dict[str, Any]:
        data = await self._call(
            self.orchestrator.privacy_decision_data,
            text,
            online_action=online_action,
            confirmed_online=confirmed_online,
            contains_file_content=contains_file_content,
            contains_memory=contains_memory,
            contains_personal_data=contains_personal_data,
            force_connectivity_check=(
                force_connectivity_check
            ),
        )
        await self.event_bus.publish(
            "privacy.checked",
            request_id=request_id,
            data={
                "online_action": online_action,
                "privacy_level": data["privacy"]["level"],
                "privacy_decision": data["privacy"]["decision"],
                "online_allowed": data["online_allowed"],
                "local_only": data["local_only"],
            },
        )
        return data

    async def list_authorizations(
        self,
        *,
        include_resolved: bool = False,
    ) -> list[dict[str, Any]]:
        del include_resolved

        def operation() -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            manager = self.orchestrator.core_runtime.permission_manager
            for request in manager.pending_requests():
                data = request.to_dict(
                    redact_keys={"code", "command", "value", "content", "token", "api_key"}
                )
                subject = data.get("subject") if isinstance(data.get("subject"), dict) else {}
                task_id = self._find_task_for_permission_request(request.request_id)
                items.append(
                    {
                        "authorization_id": request.request_id,
                        "kind": "task",
                        "status": data.get("status", "pending"),
                        "risk_level": subject.get("risk_level", "medium"),
                        "action": subject.get("action", "task_action"),
                        "agent": subject.get("agent", "core"),
                        "reason": data.get("reason", ""),
                        "created_at": data.get("created_at"),
                        "expires_at": data.get("expires_at"),
                        "arguments": subject.get("arguments", {}),
                        "task_id": task_id,
                        "step_id": subject.get("step_id"),
                    }
                )

            if self.orchestrator.pending_action is not None:
                pending = dict(self.orchestrator.pending_action)
                arguments = pending.get("arguments")
                if not isinstance(arguments, dict):
                    arguments = {}
                items.append(
                    {
                        "authorization_id": "orchestrator:pending",
                        "kind": "orchestrator",
                        "status": "pending",
                        "risk_level": "high",
                        "action": str(pending.get("action") or "action"),
                        "agent": "orchestrator",
                        "reason": self.orchestrator.pending_reason or "Confirmação necessária.",
                        "created_at": None,
                        "expires_at": None,
                        "arguments": self._redact_arguments(arguments),
                        "task_id": None,
                        "step_id": None,
                    }
                )

            items.extend(dict(item) for item in self._pending_process_authorizations.values())
            items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
            return items

        return await self._call(operation)

    async def approve_authorization(
        self,
        authorization_id: str,
        *,
        approved_by: str,
        ttl_seconds: int | None,
        request_id: str,
    ) -> dict[str, Any]:
        authorization_id = str(authorization_id).strip()
        if authorization_id == "orchestrator:pending":
            response = await self._call(self.orchestrator.ask, "AUTORIZAR")
            data = {"authorization_id": authorization_id, "response": response}
        elif authorization_id in self._pending_process_authorizations:
            pending = self._pending_process_authorizations[authorization_id]
            args = pending["arguments"]
            process_items = args.get("processes")
            if isinstance(process_items, list):
                def terminate_all() -> list[ProcessTerminationResult]:
                    return [
                        self.orchestrator.processes.terminate_process(
                            int(item["process_id"]),
                            confirmed=True,
                            force=bool(item.get("force", False)),
                            expected_create_time=float(item["expected_create_time"]),
                        )
                        for item in process_items
                    ]

                results = await self._call(terminate_all)
                data = {
                    "authorization_id": authorization_id,
                    "results": [
                        self._process_termination_data(result)
                        for result in results
                    ],
                }
            else:
                result = await self._call(
                    self.orchestrator.processes.terminate_process,
                    int(args["process_id"]),
                    confirmed=True,
                    force=bool(args.get("force", False)),
                    expected_create_time=float(args["expected_create_time"]),
                )
                data = {
                    "authorization_id": authorization_id,
                    "result": self._process_termination_data(result),
                }
            self._pending_process_authorizations.pop(authorization_id, None)
        else:
            task_id = await self._call(
                self._find_task_for_permission_request,
                authorization_id,
            )
            if task_id is None:
                raise APIError(
                    "A autorização pendente não foi encontrada.",
                    code="authorization_not_found",
                    status_code=404,
                )
            outcome = await self._call(
                self.orchestrator.core_runtime.approve_task,
                task_id,
                approved_by=approved_by,
                ttl_seconds=ttl_seconds,
            )
            data = {
                "authorization_id": authorization_id,
                "task_id": task_id,
                "outcome": outcome.to_dict(),
            }

        await self.event_bus.publish(
            "authorization.approved",
            request_id=request_id,
            data={"authorization_id": authorization_id, **data},
        )
        return data

    async def deny_authorization(
        self,
        authorization_id: str,
        *,
        reason: str,
        request_id: str,
    ) -> dict[str, Any]:
        authorization_id = str(authorization_id).strip()
        if authorization_id == "orchestrator:pending":
            response = await self._call(self.orchestrator.ask, "CANCELAR")
            data = {"authorization_id": authorization_id, "response": response}
        elif authorization_id in self._pending_process_authorizations:
            self._pending_process_authorizations.pop(authorization_id, None)
            data = {"authorization_id": authorization_id, "reason": reason}
        else:
            task_id = await self._call(
                self._find_task_for_permission_request,
                authorization_id,
            )
            if task_id is None:
                raise APIError(
                    "A autorização pendente não foi encontrada.",
                    code="authorization_not_found",
                    status_code=404,
                )
            outcome = await self._call(
                self.orchestrator.core_runtime.deny_task,
                task_id,
                reason=reason,
            )
            data = {
                "authorization_id": authorization_id,
                "task_id": task_id,
                "outcome": outcome.to_dict(),
            }

        await self.event_bus.publish(
            "authorization.denied",
            request_id=request_id,
            data={"authorization_id": authorization_id, "reason": reason},
        )
        return data

    async def history(self, *, category: str, limit: int) -> list[dict[str, Any]]:
        category = str(category).strip().casefold()

        def operation() -> list[dict[str, Any]]:
            items: list[dict[str, Any]] = []
            if category in {"all", "conversation"}:
                messages = self.orchestrator.store.get_recent_messages(limit)
                for index, message in enumerate(messages, start=1):
                    items.append(
                        {
                            "category": "conversation",
                            "id": f"message-{index}",
                            "created_at": None,
                            "title": str(message.get("role") or "message"),
                            "content": str(message.get("content") or ""),
                            "metadata": {"role": str(message.get("role") or "")},
                        }
                    )

            if category in {"all", "memory"}:
                for memory in self.orchestrator.memory_service.list_memories(limit=limit):
                    data = memory.to_dict()
                    items.append(
                        {
                            "category": "memory",
                            "id": data.get("memory_id") or data.get("id"),
                            "created_at": data.get("updated_at") or data.get("created_at"),
                            "title": data.get("key") or data.get("kind") or "Memória",
                            "content": data.get("value") or data.get("content") or "",
                            "metadata": data,
                        }
                    )

            if category in {"all", "tasks"}:
                summaries = self.orchestrator.core_runtime.list_tasks(limit=limit, offset=0)
                for summary in summaries:
                    data = summary.to_dict()
                    items.append(
                        {
                            "category": "tasks",
                            "id": data.get("task_id"),
                            "created_at": data.get("updated_at") or data.get("created_at"),
                            "title": data.get("status") or "Tarefa",
                            "content": data.get("user_request") or data.get("summary") or "",
                            "metadata": data,
                        }
                    )

            if category in {"all", "audit"}:
                for index, event in enumerate(self.orchestrator.audit_logger.read_recent(limit), start=1):
                    items.append(
                        {
                            "category": "audit",
                            "id": f"audit-{index}",
                            "created_at": event.get("timestamp"),
                            "title": event.get("action") or "Auditoria",
                            "content": event.get("details") or event.get("target") or "",
                            "metadata": event,
                        }
                    )

            items.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
            return items[:limit]

        return await self._call(operation)

    async def runtime_settings(self) -> dict[str, Any]:
        def operation() -> dict[str, Any]:
            mode = self.orchestrator.mode_status_data(force_check=False)
            providers = list(self.orchestrator.provider_manager.names())
            return {
                "mode_preference": mode["preference"],
                "effective_mode": mode["effective_mode"],
                "provider_order": list(self.orchestrator.provider_manager.config.preferred_order),
                "providers": providers,
                "models": {
                    "ollama": self.settings.model_name,
                    "lm_studio": self.settings.lm_studio_model,
                    "vllm": self.settings.vllm_model,
                },
                "restart_required_fields": [
                    "model names", "provider URLs", "context window", "voice engines"
                ],
                "persisted_at": _utc_now(),
            }

        return await self._call(operation)

    async def update_runtime_settings(
        self,
        *,
        mode_preference: str | None,
        provider_order: list[str] | None,
        request_id: str,
    ) -> dict[str, Any]:
        def operation() -> None:
            if provider_order is not None:
                self.orchestrator.provider_manager.set_preferred_order(provider_order)
            if mode_preference is not None:
                self.orchestrator.set_operation_mode(mode_preference)

        await self._call(operation)
        self.runtime_settings_store.update(
            provider_order=provider_order,
            mode_preference=mode_preference,
        )
        data = await self.runtime_settings()
        await self.event_bus.publish(
            "settings.changed",
            request_id=request_id,
            data={
                "mode_preference": data["mode_preference"],
                "provider_order": data["provider_order"],
            },
        )
        await self.event_bus.publish(
            "mode.changed",
            request_id=request_id,
            data={
                "preference": data["mode_preference"],
                "effective_mode": data["effective_mode"],
            },
        )
        return data

    async def runtime_status(self) -> dict[str, Any]:
        import psutil

        def operation() -> dict[str, Any]:
            mode = self.orchestrator.mode_status_data(force_check=False)
            process = psutil.Process(os.getpid())
            memory_info = process.memory_info()
            route = None
            last_response = self.orchestrator.llm.last_response
            if last_response is not None:
                selected = last_response.route.selected
                route = f"{selected.provider}/{selected.model}"
            pending_count = len(
                self.orchestrator.core_runtime.permission_manager.pending_requests()
            ) + len(self._pending_process_authorizations)
            if self.orchestrator.pending_action is not None:
                pending_count += 1
            return {
                "api_ready": self.ready,
                "model": self.settings.model_name,
                "provider_route": route,
                "mode": mode,
                "pending_authorizations": pending_count,
                "process": {
                    "pid": os.getpid(),
                    "cpu_percent": process.cpu_percent(interval=None),
                    "memory_bytes": memory_info.rss,
                    "memory_percent": process.memory_percent(),
                    "threads": process.num_threads(),
                },
            }

        return await self._call(operation)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await asyncio.to_thread(self.orchestrator.close)
