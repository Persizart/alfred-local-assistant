from __future__ import annotations

import ast
import hashlib
import os
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from security.audit_log import AuditLogger


class PythonRunnerError(RuntimeError):
    """Erro ao preparar ou executar código Python."""


class PythonRunnerPolicyError(PythonRunnerError):
    """Código bloqueado pela política de segurança."""


@dataclass(frozen=True, slots=True)
class PythonPolicyReport:
    risk_level: str
    source_hash: str
    findings: tuple[str, ...]

    @property
    def blocked(self) -> bool:
        return self.risk_level == "critical"

    def format_report(self) -> str:
        findings_text = (
            "\n".join(
                f"- {finding}"
                for finding in self.findings
            )
            if self.findings
            else "- Nenhum sinal crítico identificado."
        )

        return (
            f"Risco estático: {self.risk_level}\n"
            f"SHA-256: {self.source_hash}\n"
            f"Achados:\n{findings_text}"
        )


@dataclass(slots=True)
class PythonRunResult:
    command: list[str]
    return_code: int
    stdout: str
    stderr: str
    working_directory: str
    completed: bool
    timed_out: bool = False
    policy_report: PythonPolicyReport | None = None

    def format_report(self) -> str:
        stdout_text = (
            self.stdout.strip()
            or "(sem saída padrão)"
        )

        stderr_text = (
            self.stderr.strip()
            or "(sem mensagens de erro)"
        )

        command_text = subprocess.list2cmdline(
            self.command
        )

        policy_text = (
            self.policy_report.format_report()
            if self.policy_report is not None
            else "Análise estática não disponível."
        )

        return (
            f"Comando: {command_text}\n"
            f"Diretório: {self.working_directory}\n"
            f"Código de retorno: {self.return_code}\n"
            f"Concluído: {'sim' if self.completed else 'não'}\n"
            f"Tempo limite excedido: "
            f"{'sim' if self.timed_out else 'não'}\n\n"
            f"Política de segurança:\n{policy_text}\n\n"
            f"Saída:\n{stdout_text}\n\n"
            f"Erros:\n{stderr_text}"
        )


class _PythonPolicyVisitor(ast.NodeVisitor):
    BLOCKED_IMPORT_ROOTS = {
        "ctypes",
        "ftplib",
        "http",
        "importlib",
        "multiprocessing",
        "requests",
        "smtplib",
        "socket",
        "subprocess",
        "telnetlib",
        "urllib",
        "webbrowser",
        "winreg",
    }

    BLOCKED_EXACT_CALLS = {
        "__import__",
        "builtins.__import__",
        "builtins.compile",
        "builtins.eval",
        "builtins.exec",
        "compile",
        "eval",
        "exec",
        "os.popen",
        "os.remove",
        "os.removedirs",
        "os.rmdir",
        "os.startfile",
        "os.system",
        "os.unlink",
        "shutil.move",
        "shutil.rmtree",
    }

    BLOCKED_CALL_PREFIXES = {
        "os.exec",
        "os.spawn",
        "subprocess.",
    }

    BLOCKED_CALL_SUFFIXES = {
        ".rmdir",
        ".unlink",
    }

    MEDIUM_CALL_SUFFIXES = {
        ".mkdir",
        ".rename",
        ".replace",
        ".touch",
        ".write_bytes",
        ".write_text",
    }

    def __init__(self) -> None:
        self.aliases: dict[str, str] = {}
        self.critical_findings: list[str] = []
        self.medium_findings: list[str] = []

    def _add_critical(self, finding: str) -> None:
        if finding not in self.critical_findings:
            self.critical_findings.append(finding)

    def _add_medium(self, finding: str) -> None:
        if finding not in self.medium_findings:
            self.medium_findings.append(finding)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".", maxsplit=1)[0]
            local_name = alias.asname or root

            self.aliases[local_name] = alias.name

            if root.casefold() in self.BLOCKED_IMPORT_ROOTS:
                self._add_critical(
                    f"Importação bloqueada: {alias.name}"
                )

        self.generic_visit(node)

    def visit_ImportFrom(
        self,
        node: ast.ImportFrom,
    ) -> None:
        module = node.module or ""
        root = module.split(".", maxsplit=1)[0]

        if root.casefold() in self.BLOCKED_IMPORT_ROOTS:
            self._add_critical(
                f"Importação bloqueada: {module}"
            )

        for alias in node.names:
            local_name = alias.asname or alias.name

            if module:
                full_name = f"{module}.{alias.name}"
            else:
                full_name = alias.name

            self.aliases[local_name] = full_name

        self.generic_visit(node)

    def _call_name(
        self,
        node: ast.AST,
    ) -> str:
        if isinstance(node, ast.Name):
            return node.id

        if isinstance(node, ast.Attribute):
            parent = self._call_name(node.value)

            if parent:
                return f"{parent}.{node.attr}"

            return node.attr

        return ""

    def _expand_alias(self, name: str) -> str:
        if not name:
            return ""

        first, separator, remainder = name.partition(".")
        expanded = self.aliases.get(first, first)

        if separator:
            return f"{expanded}.{remainder}"

        return expanded

    @staticmethod
    def _open_mode(
        node: ast.Call,
    ) -> str | None:
        mode_node: ast.AST | None = None

        if len(node.args) >= 2:
            mode_node = node.args[1]

        for keyword in node.keywords:
            if keyword.arg == "mode":
                mode_node = keyword.value
                break

        if isinstance(mode_node, ast.Constant):
            if isinstance(mode_node.value, str):
                return mode_node.value

        return None

    def visit_Call(self, node: ast.Call) -> None:
        raw_name = self._call_name(node.func)
        call_name = self._expand_alias(raw_name)
        normalized = call_name.casefold()

        if normalized in self.BLOCKED_EXACT_CALLS:
            self._add_critical(
                f"Chamada bloqueada: {call_name}"
            )

        if any(
            normalized.startswith(prefix)
            for prefix in self.BLOCKED_CALL_PREFIXES
        ):
            self._add_critical(
                f"Chamada bloqueada: {call_name}"
            )

        if any(
            normalized.endswith(suffix)
            for suffix in self.BLOCKED_CALL_SUFFIXES
        ):
            self._add_critical(
                f"Operação destrutiva bloqueada: {call_name}"
            )

        if any(
            normalized.endswith(suffix)
            for suffix in self.MEDIUM_CALL_SUFFIXES
        ):
            self._add_medium(
                f"Operação que pode alterar arquivos: {call_name}"
            )

        if normalized in {
            "open",
            "builtins.open",
        }:
            mode = self._open_mode(node)

            if mode and any(
                flag in mode
                for flag in ("w", "a", "x", "+")
            ):
                self._add_medium(
                    f"Abertura de arquivo em modo de escrita: {mode}"
                )

        self.generic_visit(node)


class PythonRunner:
    def __init__(
        self,
        audit_logger: AuditLogger | None = None,
        timeout_seconds: int = 60,
        max_output_chars: int = 20_000,
        max_inline_code_chars: int = 10_000,
        max_file_code_chars: int = 500_000,
    ) -> None:
        self.python_executable = Path(
            sys.executable
        ).resolve()

        self.audit_logger = audit_logger
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.max_inline_code_chars = max_inline_code_chars
        self.max_file_code_chars = max_file_code_chars

        home = Path.home()

        self.allowed_roots = [
            home / "Desktop",
            home / "Documents",
            home / "Downloads",
        ]

    def _audit(
        self,
        *,
        status: str,
        risk_level: str,
        target: str,
        details: str,
    ) -> None:
        if self.audit_logger is None:
            return

        self.audit_logger.record(
            action="python_execution",
            status=status,
            risk_level=risk_level,
            source="python_runner",
            target=target,
            details=details,
        )

    def _truncate_output(
        self,
        text: str,
    ) -> str:
        if len(text) <= self.max_output_chars:
            return text

        return (
            text[:self.max_output_chars]
            + "\n... [saída reduzida pelo Alfred]"
        )

    def _is_allowed_path(
        self,
        path: Path,
    ) -> bool:
        resolved_path = path.resolve()

        for root in self.allowed_roots:
            if not root.exists():
                continue

            resolved_root = root.resolve()

            if (
                resolved_path == resolved_root
                or resolved_root in resolved_path.parents
            ):
                return True

        return False

    def _resolve_working_directory(
        self,
        working_directory: str | None,
    ) -> Path:
        if working_directory is None:
            path = Path.cwd().resolve()
        else:
            path = (
                Path(working_directory)
                .expanduser()
                .resolve()
            )

        if not path.exists():
            raise PythonRunnerError(
                "O diretório de execução não existe."
            )

        if not path.is_dir():
            raise PythonRunnerError(
                "O caminho de execução não é uma pasta."
            )

        if not self._is_allowed_path(path):
            raise PythonRunnerError(
                "O diretório deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        return path

    def _resolve_python_file(
        self,
        file_path: str,
    ) -> Path:
        path = (
            Path(file_path)
            .expanduser()
            .resolve()
        )

        if not path.exists():
            raise PythonRunnerError(
                f"O arquivo não existe: {path}"
            )

        if not path.is_file():
            raise PythonRunnerError(
                "O caminho informado não é um arquivo."
            )

        if path.suffix.casefold() != ".py":
            raise PythonRunnerError(
                "Somente arquivos .py são permitidos."
            )

        if not self._is_allowed_path(path):
            raise PythonRunnerError(
                "O arquivo Python deve estar dentro de Desktop, "
                "Documents ou Downloads."
            )

        return path

    @staticmethod
    def _source_hash(
        source: str,
    ) -> str:
        return hashlib.sha256(
            source.encode(
                "utf-8",
                errors="replace",
            )
        ).hexdigest()

    @staticmethod
    def _read_python_source(
        file_path: Path,
    ) -> str:
        try:
            with tokenize.open(file_path) as source_file:
                return source_file.read()

        except (OSError, UnicodeError) as error:
            raise PythonRunnerError(
                f"Não foi possível ler o código Python: {error}"
            ) from error

    def _analyze_source(
        self,
        source: str,
        *,
        target: str,
        max_chars: int,
    ) -> PythonPolicyReport:
        if len(source) > max_chars:
            raise PythonRunnerPolicyError(
                "O código ultrapassa o limite permitido para análise."
            )

        try:
            syntax_tree = ast.parse(
                source,
                filename=target,
                mode="exec",
            )

        except SyntaxError as error:
            line = error.lineno or "?"
            column = error.offset or "?"

            raise PythonRunnerError(
                "Erro de sintaxe Python em "
                f"linha {line}, coluna {column}: "
                f"{error.msg}"
            ) from error

        visitor = _PythonPolicyVisitor()
        visitor.visit(syntax_tree)

        findings = (
            visitor.critical_findings
            + visitor.medium_findings
        )

        if visitor.critical_findings:
            risk_level = "critical"
        elif visitor.medium_findings:
            risk_level = "medium"
        else:
            risk_level = "low"

        report = PythonPolicyReport(
            risk_level=risk_level,
            source_hash=self._source_hash(source),
            findings=tuple(findings),
        )

        if report.blocked:
            self._audit(
                status="blocked",
                risk_level="critical",
                target=target,
                details="; ".join(findings),
            )

            raise PythonRunnerPolicyError(
                "O código contém operações bloqueadas:\n"
                + "\n".join(
                    f"- {finding}"
                    for finding in findings
                )
            )

        return report

    @staticmethod
    def _prepare_environment() -> dict[str, str]:
        allowed_names = {
            "APPDATA",
            "COMSPEC",
            "HOMEDRIVE",
            "HOMEPATH",
            "LOCALAPPDATA",
            "PATH",
            "PATHEXT",
            "PROGRAMDATA",
            "SYSTEMDRIVE",
            "SYSTEMROOT",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "WINDIR",
        }

        environment = {
            name: value
            for name, value in os.environ.items()
            if name.upper() in allowed_names
        }

        environment["PYTHONIOENCODING"] = "utf-8"
        environment["PYTHONUTF8"] = "1"
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONNOUSERSITE"] = "1"

        return environment

    def _execute(
        self,
        command: list[str],
        working_directory: Path,
        *,
        target: str,
        policy_report: PythonPolicyReport,
    ) -> PythonRunResult:
        self._audit(
            status="authorized",
            risk_level=policy_report.risk_level,
            target=target,
            details=(
                f"SHA-256: {policy_report.source_hash}. "
                f"Diretório: {working_directory}"
            ),
        )

        try:
            process = subprocess.run(
                command,
                cwd=working_directory,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
                env=self._prepare_environment(),
                creationflags=getattr(
                    subprocess,
                    "CREATE_NO_WINDOW",
                    0,
                ),
            )

        except subprocess.TimeoutExpired as error:
            stdout = error.stdout or ""
            stderr = error.stderr or ""

            if isinstance(stdout, bytes):
                stdout = stdout.decode(
                    "utf-8",
                    errors="replace",
                )

            if isinstance(stderr, bytes):
                stderr = stderr.decode(
                    "utf-8",
                    errors="replace",
                )

            self._audit(
                status="failed",
                risk_level=policy_report.risk_level,
                target=target,
                details="Tempo limite excedido.",
            )

            return PythonRunResult(
                command=command,
                return_code=-1,
                stdout=self._truncate_output(stdout),
                stderr=self._truncate_output(
                    stderr
                    + "\nO código ultrapassou o limite de tempo."
                ),
                working_directory=str(working_directory),
                completed=False,
                timed_out=True,
                policy_report=policy_report,
            )

        except OSError as error:
            self._audit(
                status="failed",
                risk_level=policy_report.risk_level,
                target=target,
                details=str(error),
            )

            raise PythonRunnerError(
                f"Não foi possível iniciar o Python: {error}"
            ) from error

        completed = process.returncode == 0

        self._audit(
            status="completed" if completed else "failed",
            risk_level=policy_report.risk_level,
            target=target,
            details=(
                f"Código de retorno: {process.returncode}. "
                f"Diretório: {working_directory}"
            ),
        )

        return PythonRunResult(
            command=command,
            return_code=process.returncode,
            stdout=self._truncate_output(process.stdout),
            stderr=self._truncate_output(process.stderr),
            working_directory=str(working_directory),
            completed=completed,
            timed_out=False,
            policy_report=policy_report,
        )

    @staticmethod
    def _write_execution_snapshot(
        python_file: Path,
        source: str,
    ) -> Path:
        """
        Cria uma cópia temporária contendo exatamente o código aprovado.

        A cópia fica na mesma pasta do arquivo original para preservar
        imports locais e o comportamento esperado do script.
        """
        import tempfile

        descriptor: int | None = None
        snapshot_path: Path | None = None

        try:
            descriptor, snapshot_name = tempfile.mkstemp(
                prefix=(
                    f".{python_file.stem}"
                    ".alfred-aprovado-"
                ),
                suffix=".py",
                dir=str(python_file.parent),
                text=True,
            )

            snapshot_path = Path(
                snapshot_name
            )

            with os.fdopen(
                descriptor,
                "w",
                encoding="utf-8",
                newline="",
            ) as snapshot_file:
                descriptor = None

                snapshot_file.write(
                    source
                )

                snapshot_file.flush()

                os.fsync(
                    snapshot_file.fileno()
                )

            return snapshot_path

        except OSError as error:
            if descriptor is not None:
                try:
                    os.close(
                        descriptor
                    )

                except OSError:
                    pass

            if snapshot_path is not None:
                try:
                    snapshot_path.unlink(
                        missing_ok=True
                    )

                except OSError:
                    pass

            raise PythonRunnerError(
                "Não foi possível criar a cópia segura "
                f"para execução: {error}"
            ) from error

    def run_file(
        self,
        file_path: str,
        *,
        expected_source_hash: str,
        arguments: Sequence[str] | None = None,
        working_directory: str | None = None,
    ) -> PythonRunResult:
        expected_source_hash = (
            expected_source_hash
            .strip()
            .casefold()
        )

        if (
            len(expected_source_hash) != 64
            or any(
                character not in "0123456789abcdef"
                for character in expected_source_hash
            )
        ):
            raise PythonRunnerError(
                "A execução exige um SHA-256 válido "
                "gerado durante a autorização."
            )

        python_file = self._resolve_python_file(
            file_path
        )

        source = self._read_python_source(
            python_file
        )

        policy_report = self._analyze_source(
            source,
            target=str(python_file),
            max_chars=self.max_file_code_chars,
        )

        if (
            policy_report.source_hash
            != expected_source_hash
        ):
            self._audit(
                status="blocked",
                risk_level=(
                    policy_report.risk_level
                ),
                target=str(python_file),
                details=(
                    "O conteúdo foi alterado depois "
                    "da autorização. "
                    "SHA-256 autorizado: "
                    f"{expected_source_hash}. "
                    "SHA-256 atual: "
                    f"{policy_report.source_hash}."
                ),
            )

            raise PythonRunnerPolicyError(
                "O arquivo Python foi alterado depois "
                "da autorização. A execução foi bloqueada. "
                "Solicite uma nova análise e confirme novamente."
            )

        if working_directory is None:
            working_path = (
                python_file.parent
            )

        else:
            working_path = (
                self._resolve_working_directory(
                    working_directory
                )
            )

        snapshot_path = (
            self._write_execution_snapshot(
                python_file,
                source,
            )
        )

        command = [
            str(self.python_executable),
            "-X",
            "utf8",
            "-B",
            "-s",
            str(snapshot_path),
        ]

        if arguments:
            command.extend(
                str(argument)
                for argument in arguments
            )

        try:
            return self._execute(
                command,
                working_path,
                target=str(python_file),
                policy_report=policy_report,
            )

        finally:
            try:
                snapshot_path.unlink(
                    missing_ok=True
                )

            except OSError:
                # A falha na limpeza não altera o resultado da
                # execução. O arquivo temporário possui apenas o
                # conteúdo que já havia sido aprovado.
                pass

    def run_code(
        self,
        code: str,
        *,
        working_directory: str | None = None,
    ) -> PythonRunResult:
        code = code.strip()

        if not code:
            raise PythonRunnerError(
                "O código Python não pode estar vazio."
            )

        working_path = self._resolve_working_directory(
            working_directory
        )

        target = "codigo_python_inline"

        policy_report = self._analyze_source(
            code,
            target=target,
            max_chars=self.max_inline_code_chars,
        )

        command = [
            str(self.python_executable),
            "-I",
            "-X",
            "utf8",
            "-B",
            "-c",
            code,
        ]

        return self._execute(
            command,
            working_path,
            target=target,
            policy_report=policy_report,
        )

    def check_syntax(
        self,
        file_path: str,
    ) -> PythonRunResult:
        python_file = self._resolve_python_file(
            file_path
        )

        source = self._read_python_source(
            python_file
        )

        try:
            policy_report = self._analyze_source(
                source,
                target=str(python_file),
                max_chars=self.max_file_code_chars,
            )

        except PythonRunnerPolicyError as error:
            return PythonRunResult(
                command=[
                    "ast.parse",
                    str(python_file),
                ],
                return_code=2,
                stdout="",
                stderr=str(error),
                working_directory=str(python_file.parent),
                completed=False,
                timed_out=False,
                policy_report=None,
            )

        except PythonRunnerError as error:
            return PythonRunResult(
                command=[
                    "ast.parse",
                    str(python_file),
                ],
                return_code=1,
                stdout="",
                stderr=str(error),
                working_directory=str(python_file.parent),
                completed=False,
                timed_out=False,
                policy_report=None,
            )

        return PythonRunResult(
            command=[
                "ast.parse",
                str(python_file),
            ],
            return_code=0,
            stdout=(
                "Sintaxe Python válida. "
                "Nenhum arquivo foi executado."
            ),
            stderr="",
            working_directory=str(python_file.parent),
            completed=True,
            timed_out=False,
            policy_report=policy_report,
        )