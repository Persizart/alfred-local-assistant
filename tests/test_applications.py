from __future__ import annotations

from pathlib import Path

import pytest

from tools.applications import (
    ApplicationCandidate,
    ApplicationError,
    ApplicationTool,
)


@pytest.fixture
def application_tool() -> ApplicationTool:
    return ApplicationTool()


def test_normalize_removes_accents() -> None:
    result = ApplicationTool._normalize(
        "Configurações do Windows"
    )

    assert result == "configuracoes do windows"


@pytest.mark.parametrize(
    "application",
    [
        "cmd",
        "Prompt de Comando",
        "PowerShell",
        "Windows Terminal",
        "Regedit",
        "pwsh",
        "diskpart",
        "WSL",
    ],
)
def test_sensitive_application_names_are_blocked(
    application_tool: ApplicationTool,
    application: str,
) -> None:
    with pytest.raises(
        ApplicationError,
        match="não podem ser abertos",
    ):
        application_tool._validate_application_name(
            application
        )


@pytest.mark.parametrize(
    "executable_name",
    [
        "cmd.exe",
        "powershell.exe",
        "pwsh.exe",
        "wt.exe",
        "regedit.exe",
        "diskpart.exe",
        "wscript.exe",
        "cscript.exe",
        "mshta.exe",
        "python.exe",
    ],
)
def test_sensitive_resolved_executables_are_blocked(
    application_tool: ApplicationTool,
    executable_name: str,
) -> None:
    candidate = ApplicationCandidate(
        name="Aplicativo aparentemente seguro",
        target=(
            "C:\\Windows\\System32\\"
            + executable_name
        ),
        source="Registro do Windows",
    )

    with pytest.raises(
        ApplicationError,
        match="executável sensível",
    ):
        application_tool._validate_candidate(
            candidate
        )


def test_direct_cmd_path_is_blocked(
    application_tool: ApplicationTool,
    tmp_path: Path,
) -> None:
    executable_path = (
        tmp_path
        / "cmd.exe"
    )

    executable_path.write_bytes(
        b"MZ"
    )

    with pytest.raises(
        ApplicationError
    ):
        application_tool.open(
            str(executable_path)
        )


def test_direct_powershell_path_is_blocked(
    application_tool: ApplicationTool,
    tmp_path: Path,
) -> None:
    executable_path = (
        tmp_path
        / "powershell.exe"
    )

    executable_path.write_bytes(
        b"MZ"
    )

    with pytest.raises(
        ApplicationError
    ):
        application_tool.open(
            str(executable_path)
        )


@pytest.mark.parametrize(
    "extension",
    [
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".js",
        ".hta",
        ".reg",
        ".py",
        ".sh",
    ],
)
def test_script_paths_are_blocked(
    application_tool: ApplicationTool,
    tmp_path: Path,
    extension: str,
) -> None:
    script_path = (
        tmp_path
        / f"arquivo{extension}"
    )

    script_path.write_text(
        "conteúdo de teste",
        encoding="utf-8",
    )

    candidate = ApplicationCandidate(
        name="Arquivo de teste",
        target=str(script_path),
        source="Caminho informado",
    )

    with pytest.raises(
        ApplicationError
    ):
        application_tool._validate_candidate(
            candidate
        )


def test_direct_shortcut_path_is_blocked(
    application_tool: ApplicationTool,
    tmp_path: Path,
) -> None:
    shortcut_path = (
        tmp_path
        / "atalho.lnk"
    )

    shortcut_path.write_bytes(
        b"atalho de teste"
    )

    candidate = ApplicationCandidate(
        name="Atalho",
        target=str(shortcut_path),
        source="Caminho informado",
    )

    with pytest.raises(
        ApplicationError,
        match="Atalhos informados",
    ):
        application_tool._validate_candidate(
            candidate
        )


def test_start_menu_shortcut_is_accepted(
    application_tool: ApplicationTool,
    tmp_path: Path,
) -> None:
    shortcut_path = (
        tmp_path
        / "Programa Seguro.lnk"
    )

    shortcut_path.write_bytes(
        b"atalho de teste"
    )

    candidate = ApplicationCandidate(
        name="Programa Seguro",
        target=str(shortcut_path),
        source="Menu Iniciar",
    )

    application_tool._validate_candidate(
        candidate
    )


def test_unknown_protocol_is_blocked(
    application_tool: ApplicationTool,
) -> None:
    candidate = ApplicationCandidate(
        name="Aplicativo desconhecido",
        target="protocolo-perigoso://executar",
        source="Teste",
    )

    with pytest.raises(
        ApplicationError,
        match="protocolo localizado não é permitido",
    ):
        application_tool._validate_candidate(
            candidate
        )


@pytest.mark.parametrize(
    "target",
    [
        "steam://open/main",
        "ms-settings:",
        "ms-windows-store:",
        "https://example.com",
    ],
)
def test_allowed_protocols_are_accepted(
    application_tool: ApplicationTool,
    target: str,
) -> None:
    candidate = ApplicationCandidate(
        name="Aplicativo seguro",
        target=target,
        source="Teste",
    )

    application_tool._validate_candidate(
        candidate
    )


def test_safe_executable_is_accepted(
    application_tool: ApplicationTool,
    tmp_path: Path,
) -> None:
    executable_path = (
        tmp_path
        / "programa-seguro.exe"
    )

    executable_path.write_bytes(
        b"MZ"
    )

    candidate = ApplicationCandidate(
        name="Programa Seguro",
        target=str(executable_path),
        source="Pasta de instalação",
    )

    application_tool._validate_candidate(
        candidate
    )


def test_builtin_notepad_is_accepted(
    application_tool: ApplicationTool,
) -> None:
    candidate = (
        application_tool
        ._find_candidate(
            "notepad"
        )
    )

    assert candidate.target == (
        "notepad.exe"
    )

    application_tool._validate_candidate(
        candidate
    )


def test_path_environment_cannot_bypass_block(
    application_tool: ApplicationTool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "tools.applications.shutil.which",
        lambda _: (
            "C:\\Windows\\System32\\cmd.exe"
        ),
    )

    candidate = (
        application_tool
        ._candidate_from_path_environment(
            "editor-seguro"
        )
    )

    assert candidate is not None

    with pytest.raises(
    ApplicationError,
):
        application_tool._validate_candidate(
            candidate
        )


def test_sensitive_index_candidate_is_hidden(
    application_tool: ApplicationTool,
) -> None:
    application_tool._application_index.clear()
    application_tool._index_created = True

    application_tool._add_candidate(
        ApplicationCandidate(
            name="Editor falso",
            target=(
                "C:\\Windows\\System32\\cmd.exe"
            ),
            source="Registro do Windows",
        )
    )

    available = (
        application_tool
        .available_applications()
    )

    assert "Editor falso" not in available