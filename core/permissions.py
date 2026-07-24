from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum


class PermissionLevel(str, Enum):
    READ_ONLY = "read_only"
    SAFE_ACTION = "safe_action"
    CONFIRMATION_REQUIRED = "confirmation_required"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class PermissionDecision:
    level: PermissionLevel
    allowed: bool
    requires_confirmation: bool
    reason: str


class PermissionPolicy:
    """
    Classifica comandos antes da execução.

    Este módulo não executa comandos. Ele apenas decide se uma ação:
    - pode ser executada;
    - exige confirmação;
    - deve ser bloqueada.
    """

    BLOCKED_PATTERNS = (
        r"\bformat\b",
        r"\bdiskpart\b",
        r"\bcipher\s+/w\b",
        r"\bdel\s+/[fsq]*\s+[a-z]:\\\b",
        r"\brd\s+/s\b",
        r"\brmdir\s+/s\b",
        r"\bremove-item\b.*\b-recurse\b.*\b-force\b",
        r"\bshutdown\b",
        r"\brestart-computer\b",
        r"\bstop-computer\b",
        r"\bbcdedit\b",
        r"\bbootrec\b",
        r"\breg\s+delete\b",
        r"\bnet\s+user\b.*\b/delete\b",
        r"\bnetsh\s+advfirewall\b.*\boff\b",
        r"\bset-mppreference\b.*\bdisable\b",
        r"\bstop-service\b.*\bwindefend\b",
        r"\btaskkill\b.*\b/f\b.*\bwinlogon\b",
        r"\binvoke-expression\b",
        r"\biex\b",
        r"\bfrombase64string\b",
        r"\bpowershell\b.*\b-enc\b",
    )

    READ_ONLY_PREFIXES = (
        "dir",
        "ls",
        "get-childitem",
        "pwd",
        "get-location",
        "type",
        "cat",
        "get-content",
        "where",
        "where.exe",
        "whoami",
        "hostname",
        "ipconfig",
        "ping",
        "tracert",
        "nslookup",
        "get-process",
        "get-service",
        "get-computerinfo",
        "get-mpcomputerstatus",
        "git status",
        "git log",
        "git diff",
        "python --version",
        "python -m pip list",
        "pip list",
        "ollama list",
        "ollama ps",
    )

    SAFE_ACTION_PREFIXES = (
        "mkdir",
        "new-item -itemtype directory",
        "code ",
        "start ",
        "explorer ",
        "git init",
        "git add",
        "git commit",
        "python -m py_compile",
        "python -m compileall",
        "python -m pytest",
    )

    CONFIRMATION_PREFIXES = (
        "copy",
        "copy-item",
        "move",
        "move-item",
        "rename-item",
        "set-content",
        "add-content",
        "remove-item",
        "del",
        "erase",
        "rmdir",
        "rd",
        "git push",
        "git pull",
        "git checkout",
        "git reset",
        "python -m pip install",
        "pip install",
        "winget install",
        "winget uninstall",
        "choco install",
        "choco uninstall",
        "ollama pull",
        "ollama rm",
        "start-process",
        "stop-process",
        "restart-service",
        "set-service",
        "reg add",
        "schtasks",
    )

    @staticmethod
    def _normalize(command: str) -> str:
        return " ".join(command.strip().lower().split())

    def evaluate(self, command: str) -> PermissionDecision:
        normalized = self._normalize(command)

        if not normalized:
            return PermissionDecision(
                level=PermissionLevel.BLOCKED,
                allowed=False,
                requires_confirmation=False,
                reason="O comando está vazio.",
            )

        for pattern in self.BLOCKED_PATTERNS:
            if re.search(pattern, normalized, flags=re.IGNORECASE):
                return PermissionDecision(
                    level=PermissionLevel.BLOCKED,
                    allowed=False,
                    requires_confirmation=False,
                    reason=(
                        "O comando corresponde a uma operação crítica "
                        "ou potencialmente destrutiva."
                    ),
                )

        if normalized.startswith(self.READ_ONLY_PREFIXES):
            return PermissionDecision(
                level=PermissionLevel.READ_ONLY,
                allowed=True,
                requires_confirmation=False,
                reason="Comando classificado como somente leitura.",
            )

        if normalized.startswith(self.SAFE_ACTION_PREFIXES):
            return PermissionDecision(
                level=PermissionLevel.SAFE_ACTION,
                allowed=True,
                requires_confirmation=False,
                reason="Comando classificado como ação local de baixo risco.",
            )

        if normalized.startswith(self.CONFIRMATION_PREFIXES):
            return PermissionDecision(
                level=PermissionLevel.CONFIRMATION_REQUIRED,
                allowed=True,
                requires_confirmation=True,
                reason=(
                    "O comando pode modificar arquivos, programas "
                    "ou configurações e exige confirmação."
                ),
            )

        return PermissionDecision(
            level=PermissionLevel.CONFIRMATION_REQUIRED,
            allowed=True,
            requires_confirmation=True,
            reason=(
                "O comando não está na lista de ações conhecidas "
                "e exige confirmação antes da execução."
            ),
        )