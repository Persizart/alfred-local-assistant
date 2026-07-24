from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class AuditLogError(RuntimeError):
    """Erro ao gravar ou consultar o registro de auditoria."""


@dataclass(slots=True)
class AuditEvent:
    timestamp: str
    action: str
    status: str
    risk_level: str
    source: str
    target: str | None = None
    details: str | None = None


class AuditLogger:
    VALID_STATUS = {
        "requested",
        "authorized",
        "denied",
        "completed",
        "failed",
        "blocked",
    }

    VALID_RISK_LEVELS = {
        "read_only",
        "low",
        "medium",
        "high",
        "critical",
    }

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _utc_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _sanitize_text(
        value: str | None,
        max_length: int = 2_000,
    ) -> str | None:
        if value is None:
            return None

        sanitized = value.replace("\x00", "").strip()

        if len(sanitized) > max_length:
            return sanitized[:max_length] + "... [conteúdo reduzido]"

        return sanitized

    def record(
        self,
        action: str,
        status: str,
        risk_level: str,
        source: str = "alfred",
        target: str | None = None,
        details: str | None = None,
    ) -> AuditEvent:
        action = action.strip()
        status = status.strip().lower()
        risk_level = risk_level.strip().lower()
        source = source.strip()

        if not action:
            raise AuditLogError("A ação do evento não pode estar vazia.")

        if status not in self.VALID_STATUS:
            raise AuditLogError(
                f"Status de auditoria inválido: {status}"
            )

        if risk_level not in self.VALID_RISK_LEVELS:
            raise AuditLogError(
                f"Nível de risco inválido: {risk_level}"
            )

        event = AuditEvent(
            timestamp=self._utc_timestamp(),
            action=self._sanitize_text(action, 200) or "unknown",
            status=status,
            risk_level=risk_level,
            source=self._sanitize_text(source, 100) or "alfred",
            target=self._sanitize_text(target, 1_000),
            details=self._sanitize_text(details),
        )

        serialized_event = json.dumps(
            asdict(event),
            ensure_ascii=False,
        )

        try:
            with self._lock:
                with self.log_path.open(
                    "a",
                    encoding="utf-8",
                ) as log_file:
                    log_file.write(serialized_event + "\n")

        except OSError as error:
            raise AuditLogError(
                f"Não foi possível gravar o log de auditoria: {error}"
            ) from error

        return event

    def read_recent(
        self,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if limit < 1:
            raise AuditLogError(
                "O limite deve ser maior ou igual a 1."
            )

        if not self.log_path.exists():
            return []

        try:
            lines = self.log_path.read_text(
                encoding="utf-8",
            ).splitlines()

        except OSError as error:
            raise AuditLogError(
                f"Não foi possível ler o log de auditoria: {error}"
            ) from error

        events: list[dict[str, Any]] = []

        for line in lines[-limit:]:
            try:
                event = json.loads(line)

            except json.JSONDecodeError:
                continue

            if isinstance(event, dict):
                events.append(event)

        return events