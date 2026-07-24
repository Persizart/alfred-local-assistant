from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from core.permissions import PermissionLevel, PermissionPolicy
from security.audit_log import AuditLogger


class TerminalError(RuntimeError):
    """Erro ao preparar ou executar um comando."""


class TerminalPermissionError(TerminalError):
    """Comando bloqueado pela política de segurança."""


class TerminalConfirmationRequired(TerminalError):
    """O comando exige confirmação explícita do usuário."""

    def __init__(self, command: str, reason: str) -> None:
        self.command = command
        self.reason = reason

        super().__init__(
            "Este comando exige confirmação antes da execução."
        )


@dataclass(slots=True)
class TerminalResult:
    command: str
    return_code: int
    stdout: str
    stderr: str
    permission_level: str
    completed: bool

    def format_report(self) -> str:
        stdout_text = self.stdout.strip() or "(sem saída padrão)"
        stderr_text = self.stderr.strip() or "(sem mensagens de erro)"

        return (
            f"Comando: {self.command}\n"
            f"Nível de permissão: {self.permission_level}\n"
            f"Código de retorno: {self.return_code}\n"
            f"Concluído: {'sim' if self.completed else 'não'}\n\n"
            f"Saída:\n{stdout_text}\n\n"
            f"Erros:\n{stderr_text}"
        )


class TerminalTool:
    def __init__(
        self,
        audit_logger: AuditLogger,
        timeout_seconds: int = 120,
        max_output_chars: int = 20_000,
    ) -> None:
        self.audit_logger = audit_logger
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.permission_policy = PermissionPolicy()

        self.powershell_path = shutil.which("powershell.exe")

        if not self.powershell_path:
            raise TerminalError(
                "Não foi possível localizar o PowerShell."
            )

        home = Path.home()

        self.allowed_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
        ]

    def _resolve_working_directory(
        self,
        working_directory: str | None,
    ) -> Path:
        if working_directory is None:
            return Path.cwd().resolve()

        path = Path(working_directory).expanduser().resolve()

        is_allowed = any(
            path == root.resolve() or root.resolve() in path.parents
            for root in self.allowed_roots
            if root.exists()
        )

        if not is_allowed:
            raise TerminalError(
                "O diretório de execução deve estar dentro de "
                "Desktop, Documents ou Downloads."
            )

        if not path.exists():
            raise TerminalError(
                "O diretório de execução não existe."
            )

        if not path.is_dir():
            raise TerminalError(
                "O caminho informado não é uma pasta."
            )

        return path

    def _truncate_output(self, text: str) -> str:
        if len(text) <= self.max_output_chars:
            return text

        return (
            text[:self.max_output_chars]
            + "\n... [saída reduzida pelo Alfred]"
        )

    @staticmethod
    def _risk_level(
        permission_level: PermissionLevel,
    ) -> str:
        mapping = {
            PermissionLevel.READ_ONLY: "read_only",
            PermissionLevel.SAFE_ACTION: "low",
            PermissionLevel.CONFIRMATION_REQUIRED: "medium",
            PermissionLevel.BLOCKED: "critical",
        }

        return mapping[permission_level]

    def run(
        self,
        command: str,
        *,
        confirmed: bool = False,
        working_directory: str | None = None,
    ) -> TerminalResult:
        command = command.strip()

        if not command:
            raise TerminalError(
                "O comando não pode estar vazio."
            )

        decision = self.permission_policy.evaluate(command)
        risk_level = self._risk_level(decision.level)

        self.audit_logger.record(
            action="terminal_command",
            status="requested",
            risk_level=risk_level,
            source="terminal_tool",
            target=command,
            details=decision.reason,
        )

        if not decision.allowed:
            self.audit_logger.record(
                action="terminal_command",
                status="blocked",
                risk_level=risk_level,
                source="terminal_tool",
                target=command,
                details=decision.reason,
            )

            raise TerminalPermissionError(
                f"Comando bloqueado: {decision.reason}"
            )

        if decision.requires_confirmation and not confirmed:
            self.audit_logger.record(
                action="terminal_command",
                status="denied",
                risk_level=risk_level,
                source="terminal_tool",
                target=command,
                details=(
                    "Execução não iniciada porque ainda não houve "
                    "confirmação explícita."
                ),
            )

            raise TerminalConfirmationRequired(
                command=command,
                reason=decision.reason,
            )

        working_path = self._resolve_working_directory(
            working_directory
        )

        self.audit_logger.record(
            action="terminal_command",
            status="authorized",
            risk_level=risk_level,
            source="terminal_tool",
            target=command,
            details=f"Diretório: {working_path}",
        )

        powershell_preamble = (
            "$PSDefaultParameterValues['*:Encoding'] = 'utf8'; "
            "[Console]::InputEncoding = "
            "[System.Text.UTF8Encoding]::new($false); "
            "[Console]::OutputEncoding = "
            "[System.Text.UTF8Encoding]::new($false); "
            "$OutputEncoding = [Console]::OutputEncoding; "
        )

        prepared_command = powershell_preamble + command

        process_command = [
            self.powershell_path,
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "RemoteSigned",
            "-Command",
            prepared_command,
        ]

        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUTF8"] = "1"

        try:
            process = subprocess.run(
                process_command,
                cwd=working_path,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
                env=environment,
                creationflags=getattr(
                    subprocess,
                    "CREATE_NO_WINDOW",
                    0,
                ),
            )

        except subprocess.TimeoutExpired as error:
            self.audit_logger.record(
                action="terminal_command",
                status="failed",
                risk_level=risk_level,
                source="terminal_tool",
                target=command,
                details="Tempo limite excedido.",
            )

            raise TerminalError(
                "O comando ultrapassou o limite de tempo."
            ) from error

        except OSError as error:
            self.audit_logger.record(
                action="terminal_command",
                status="failed",
                risk_level=risk_level,
                source="terminal_tool",
                target=command,
                details=str(error),
            )

            raise TerminalError(
                f"Não foi possível executar o comando: {error}"
            ) from error

        stdout = self._truncate_output(process.stdout)
        stderr = self._truncate_output(process.stderr)
        completed = process.returncode == 0

        self.audit_logger.record(
            action="terminal_command",
            status="completed" if completed else "failed",
            risk_level=risk_level,
            source="terminal_tool",
            target=command,
            details=(
                f"Código de retorno: {process.returncode}. "
                f"Diretório: {working_path}"
            ),
        )

        return TerminalResult(
            command=command,
            return_code=process.returncode,
            stdout=stdout,
            stderr=stderr,
            permission_level=decision.level.value,
            completed=completed,
        )