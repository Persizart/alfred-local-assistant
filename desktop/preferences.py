from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import BASE_DIR


@dataclass(slots=True)
class DesktopPreferences:
    start_minimized: bool = False
    minimize_to_tray: bool = True
    show_system_messages: bool = True
    voice_enabled: bool = True
    continuous_voice_enabled: bool = True
    require_wake_word: bool = True
    speak_responses: bool = True
    tts_provider: str = "elevenlabs"
    elevenlabs_voice_id: str = ""
    kokoro_voice: str = "pm_alex"
    status_refresh_seconds: int = 5
    theme_mode: str = "dark"
    accent_color: str = "#79A7FF"
    background_image: str = ""
    background_brightness: int = 100
    panel_opacity: int = 28
    background_blur: int = 0
    animations_enabled: bool = True
    appearance_version: int = 3

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> DesktopPreferences:
        defaults = cls()
        try:
            appearance_version = int(value.get("appearance_version", 0))
        except (TypeError, ValueError):
            appearance_version = 0
        background_brightness = value.get(
            "background_brightness",
            defaults.background_brightness,
        )
        panel_opacity = value.get("panel_opacity", defaults.panel_opacity)
        background_blur = value.get("background_blur", defaults.background_blur)
        if appearance_version < defaults.appearance_version:
            if background_brightness in {42, 92}:
                background_brightness = defaults.background_brightness
            if panel_opacity == 76:
                panel_opacity = defaults.panel_opacity
            if background_blur == 18:
                background_blur = defaults.background_blur
        return cls(
            start_minimized=bool(
                value.get("start_minimized", defaults.start_minimized)
            ),
            minimize_to_tray=bool(
                value.get("minimize_to_tray", defaults.minimize_to_tray)
            ),
            show_system_messages=bool(
                value.get("show_system_messages", defaults.show_system_messages)
            ),
            voice_enabled=bool(value.get("voice_enabled", defaults.voice_enabled)),
            continuous_voice_enabled=bool(
                value.get("continuous_voice_enabled", defaults.continuous_voice_enabled)
            ),
            require_wake_word=bool(
                value.get("require_wake_word", defaults.require_wake_word)
            ),
            speak_responses=bool(
                value.get("speak_responses", defaults.speak_responses)
            ),
            tts_provider=(
                str(
                    value.get("tts_provider", defaults.tts_provider)
                ).strip().casefold()
                if str(
                    value.get("tts_provider", defaults.tts_provider)
                ).strip().casefold()
                in {"elevenlabs", "kokoro"}
                else defaults.tts_provider
            ),
            elevenlabs_voice_id=str(
                value.get(
                    "elevenlabs_voice_id",
                    defaults.elevenlabs_voice_id,
                )
            ).strip(),
            kokoro_voice=(
                str(
                    value.get("kokoro_voice", defaults.kokoro_voice)
                ).strip().casefold()
                if str(
                    value.get("kokoro_voice", defaults.kokoro_voice)
                ).strip().casefold()
                in {"pm_alex", "pm_santa", "pf_dora"}
                else defaults.kokoro_voice
            ),
            status_refresh_seconds=max(
                2,
                min(
                    60,
                    int(
                        value.get(
                            "status_refresh_seconds", defaults.status_refresh_seconds
                        )
                    ),
                ),
            ),
            theme_mode=(
                str(value.get("theme_mode", defaults.theme_mode)).strip().casefold()
                if str(value.get("theme_mode", defaults.theme_mode)).strip().casefold()
                in {"light", "dark", "system"}
                else defaults.theme_mode
            ),
            accent_color=cls._color(
                value.get("accent_color"),
                defaults.accent_color,
            ),
            background_image=str(
                value.get("background_image", defaults.background_image)
            ).strip(),
            background_brightness=max(
                10,
                min(
                    100,
                    int(background_brightness),
                ),
            ),
            panel_opacity=max(
                8,
                min(
                    85,
                    int(panel_opacity),
                ),
            ),
            background_blur=max(
                0,
                min(
                    40,
                    int(background_blur),
                ),
            ),
            animations_enabled=bool(
                value.get("animations_enabled", defaults.animations_enabled)
            ),
            appearance_version=defaults.appearance_version,
        )

    @staticmethod
    def _color(value: object, default: str) -> str:
        text = str(value or "").strip().upper()
        if (
            len(text) == 7
            and text.startswith("#")
            and all(character in "0123456789ABCDEF" for character in text[1:])
        ):
            return text
        return default

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DesktopPreferencesStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = (path or (BASE_DIR / "data" / "desktop_settings.json")).resolve()

    def load(self) -> DesktopPreferences:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return DesktopPreferences()
        return DesktopPreferences.from_mapping(value if isinstance(value, dict) else {})

    def save(self, preferences: DesktopPreferences) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(preferences.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)
