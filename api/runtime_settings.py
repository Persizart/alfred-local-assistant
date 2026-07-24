from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(slots=True)
class RuntimeSettingsStore:
    """Persistência pequena para preferências mutáveis do backend local."""

    path: Path
    values: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.path = Path(self.path).expanduser().resolve()
        self.values = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            if not self.path.exists():
                return {}
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.values, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.path)

    def provider_order(self) -> tuple[str, ...] | None:
        raw = self.values.get("provider_order")
        if not isinstance(raw, list):
            return None
        result = tuple(str(item).strip() for item in raw if str(item).strip())
        return result or None

    def mode_preference(self) -> str | None:
        value = str(self.values.get("mode_preference") or "").strip().casefold()
        return value if value in {"auto", "offline", "online"} else None

    def update(
        self,
        *,
        provider_order: Iterable[str] | None = None,
        mode_preference: str | None = None,
    ) -> None:
        if provider_order is not None:
            self.values["provider_order"] = [
                str(item).strip() for item in provider_order if str(item).strip()
            ]
        if mode_preference is not None:
            self.values["mode_preference"] = str(mode_preference).strip().casefold()
        self.save()
