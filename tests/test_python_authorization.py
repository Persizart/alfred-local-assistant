from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from core.orchestrator import AlfredOrchestrator
from tools.python_runner import (
    PythonPolicyReport,
    PythonRunner,
    PythonRunnerError,
    PythonRunnerPolicyError,
)


@pytest.fixture
def runner(
    tmp_path: Path,
) -> PythonRunner:
    python_runner = PythonRunner(
        timeout_seconds=5,
    )

    python_runner.allowed_roots = [
        tmp_path,
    ]

    return python_runner


def create_safe_script(
    tmp_path: Path,
    content: str = "print('EXECUCAO_APROVADA')",
) -> Path:
    script_path = (
        tmp_path
        / "script_seguro.py"
    )

    script_path.write_text(
        content,
        encoding="utf-8",
    )

    return script_path


def approved_hash(
    runner: PythonRunner,
    script_path: Path,
) -> str:
    syntax_result = (
        runner.check_syntax(
            str(script_path)
        )
    )

    assert syntax_result.completed
    assert (
        syntax_result.policy_report
        is not None
    )

    return (
        syntax_result
        .policy_report
        .source_hash
    )


def test_syntax_analysis_generates_sha256(
    runner: PythonRunner,
    tmp_path: Path,
) -> None:
    script_path = create_safe_script(
        tmp_path
    )

    source_hash = approved_hash(
        runner,
        script_path,
    )

    assert len(source_hash) == 64

    assert all(
        character
        in "0123456789abcdef"
        for character
        in source_hash
    )


def test_file_runs_with_approved_hash(
    runner: PythonRunner,
    tmp_path: Path,
) -> None:
    script_path = create_safe_script(
        tmp_path
    )

    source_hash = approved_hash(
        runner,
        script_path,
    )

    result = runner.run_file(
        str(script_path),
        expected_source_hash=source_hash,
    )

    assert result.completed
    assert result.return_code == 0

    assert (
        result.stdout.strip()
        == "EXECUCAO_APROVADA"
    )

    assert (
        result.policy_report
        is not None
    )

    assert (
        result.policy_report.source_hash
        == source_hash
    )


def test_invalid_hash_is_rejected(
    runner: PythonRunner,
    tmp_path: Path,
) -> None:
    script_path = create_safe_script(
        tmp_path
    )

    with pytest.raises(
        PythonRunnerError,
        match="SHA-256 válido",
    ):
        runner.run_file(
            str(script_path),
            expected_source_hash="hash-invalido",
        )


def test_changed_file_is_blocked(
    runner: PythonRunner,
    tmp_path: Path,
) -> None:
    script_path = create_safe_script(
        tmp_path
    )

    source_hash = approved_hash(
        runner,
        script_path,
    )

    script_path.write_text(
        "print('CONTEUDO_ALTERADO')",
        encoding="utf-8",
    )

    with pytest.raises(
        PythonRunnerPolicyError,
        match="alterado depois da autorização",
    ):
        runner.run_file(
            str(script_path),
            expected_source_hash=source_hash,
        )


def test_approved_snapshot_is_executed(
    runner: PythonRunner,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script_path = create_safe_script(
        tmp_path,
        content=(
            "print('CONTEUDO_APROVADO')"
        ),
    )

    source_hash = approved_hash(
        runner,
        script_path,
    )

    original_execute = (
        runner._execute
    )

    def mutate_original_before_execution(
        command: list[str],
        working_directory: Path,
        *,
        target: str,
        policy_report: PythonPolicyReport,
    ):
        script_path.write_text(
            "print('CONTEUDO_TROCADO')",
            encoding="utf-8",
        )

        return original_execute(
            command,
            working_directory,
            target=target,
            policy_report=policy_report,
        )

    monkeypatch.setattr(
        runner,
        "_execute",
        mutate_original_before_execution,
    )

    result = runner.run_file(
        str(script_path),
        expected_source_hash=source_hash,
    )

    assert result.completed

    assert (
        result.stdout.strip()
        == "CONTEUDO_APROVADO"
    )

    assert (
        script_path.read_text(
            encoding="utf-8"
        )
        == "print('CONTEUDO_TROCADO')"
    )


def test_execution_snapshot_is_removed(
    runner: PythonRunner,
    tmp_path: Path,
) -> None:
    script_path = create_safe_script(
        tmp_path
    )

    source_hash = approved_hash(
        runner,
        script_path,
    )

    result = runner.run_file(
        str(script_path),
        expected_source_hash=source_hash,
    )

    snapshot_path = Path(
        result.command[-1]
    )

    assert (
        ".alfred-aprovado-"
        in snapshot_path.name
    )

    assert not snapshot_path.exists()


@dataclass
class FakeSyntaxResult:
    completed: bool
    stderr: str
    policy_report: (
        PythonPolicyReport | None
    )


@dataclass
class FakeFormattedResult:
    text: str

    def format_report(self) -> str:
        return self.text


class FakePythonRunner:
    def __init__(
        self,
        source_hash: str,
    ) -> None:
        self.source_hash = source_hash
        self.received_hash: (
            str | None
        ) = None

        self.received_file: (
            str | None
        ) = None

    def check_syntax(
        self,
        file_path: str,
    ) -> FakeSyntaxResult:
        del file_path

        return FakeSyntaxResult(
            completed=True,
            stderr="",
            policy_report=(
                PythonPolicyReport(
                    risk_level="low",
                    source_hash=(
                        self.source_hash
                    ),
                    findings=(),
                )
            ),
        )

    def run_file(
        self,
        file_path: str,
        *,
        expected_source_hash: str,
        arguments: list[str] | None = None,
        working_directory: str | None = None,
    ) -> FakeFormattedResult:
        del arguments
        del working_directory

        self.received_file = (
            file_path
        )

        self.received_hash = (
            expected_source_hash
        )

        return FakeFormattedResult(
            "Execução simulada com sucesso."
        )


def create_test_orchestrator(
    fake_runner: FakePythonRunner,
) -> AlfredOrchestrator:
    orchestrator = object.__new__(
        AlfredOrchestrator
    )

    orchestrator.python_runner = (
        fake_runner
    )

    orchestrator.pending_action = None
    orchestrator.pending_reason = None

    return orchestrator


def test_orchestrator_stores_approved_hash() -> None:
    source_hash = "a" * 64

    fake_runner = FakePythonRunner(
        source_hash
    )

    orchestrator = (
        create_test_orchestrator(
            fake_runner
        )
    )

    confirmation_message = (
        orchestrator
        ._set_pending_action(
            "run_python_file",
            {
                "file_path": (
                    "C:\\Documentos"
                    "\\script.py"
                ),
            },
            "Teste de autorização.",
        )
    )

    assert (
        source_hash
        in confirmation_message
    )

    assert (
        orchestrator.pending_action
        is not None
    )

    pending_arguments = (
        orchestrator
        .pending_action[
            "arguments"
        ]
    )

    assert (
        pending_arguments[
            "expected_source_hash"
        ]
        == source_hash
    )


def test_orchestrator_passes_hash_to_runner() -> None:
    source_hash = "b" * 64

    fake_runner = FakePythonRunner(
        source_hash
    )

    orchestrator = (
        create_test_orchestrator(
            fake_runner
        )
    )

    orchestrator._set_pending_action(
        "run_python_file",
        {
            "file_path": (
                "C:\\Documentos"
                "\\script.py"
            ),
        },
        "Teste de autorização.",
    )

    result = (
        orchestrator
        ._execute_confirmed_pending_action()
    )

    assert (
        "Execução simulada com sucesso."
        in result
    )

    assert (
        fake_runner.received_hash
        == source_hash
    )

    assert (
        fake_runner.received_file
        == (
            "C:\\Documentos"
            "\\script.py"
        )
    )

    assert (
        orchestrator.pending_action
        is None
    )


def test_orchestrator_rejects_execution_without_hash() -> None:
    fake_runner = FakePythonRunner(
        "c" * 64
    )

    orchestrator = (
        create_test_orchestrator(
            fake_runner
        )
    )

    with pytest.raises(
        PythonRunnerError,
        match="SHA-256 aprovado",
    ):
        orchestrator.run_python_file(
            "C:\\Documentos\\script.py"
        )