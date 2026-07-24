from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Callable

from desktop.models import (
    DesktopStatus,
    STATUS_LABELS,
)


class VoiceControls(ttk.Frame):
    """Controles de voz simples, contínua e leitura em voz alta."""

    def __init__(
        self,
        master: tk.Misc,
        *,
        on_voice: Callable[[], None],
        on_continuous_voice: Callable[[], None],
    ) -> None:
        super().__init__(
            master
        )
        self.columnconfigure(
            2,
            weight=1,
        )

        self._busy = False
        self._enabled = True
        self._continuous_active = False
        self._continuous_stopping = False

        self.speak_typed_responses = tk.BooleanVar(
            value=False
        )
        self.status_text = tk.StringVar(
            value=STATUS_LABELS[
                DesktopStatus.READY
            ]
        )

        self.voice_button = ttk.Button(
            self,
            text="Falar",
            command=on_voice,
            width=12,
        )
        self.voice_button.grid(
            row=0,
            column=0,
            padx=(0, 8),
        )

        self.continuous_button = ttk.Button(
            self,
            text="Conversa contínua",
            command=on_continuous_voice,
            width=19,
        )
        self.continuous_button.grid(
            row=0,
            column=1,
            padx=(0, 10),
        )

        self.speak_checkbutton = ttk.Checkbutton(
            self,
            text="Ler respostas digitadas",
            variable=self.speak_typed_responses,
        )
        self.speak_checkbutton.grid(
            row=0,
            column=2,
            sticky="w",
        )

        self.status_label = ttk.Label(
            self,
            textvariable=self.status_text,
            anchor="e",
        )
        self.status_label.grid(
            row=0,
            column=3,
            sticky="e",
        )

        self._refresh_states()

    def set_status(
        self,
        status: DesktopStatus,
    ) -> None:
        self.status_text.set(
            STATUS_LABELS[status]
        )

    def set_busy(
        self,
        busy: bool,
    ) -> None:
        self._busy = bool(
            busy
        )
        self._refresh_states()

    def set_enabled(
        self,
        enabled: bool,
    ) -> None:
        self._enabled = bool(
            enabled
        )
        self._refresh_states()

    def set_continuous_active(
        self,
        active: bool,
    ) -> None:
        self._continuous_active = bool(
            active
        )
        self._continuous_stopping = False
        self._refresh_states()

    def set_continuous_stopping(
        self,
        stopping: bool,
    ) -> None:
        self._continuous_stopping = bool(
            stopping
        )
        self._refresh_states()

    def _refresh_states(
        self,
    ) -> None:
        normal_disabled = (
            not self._enabled
            or self._busy
            or self._continuous_active
            or self._continuous_stopping
        )
        self.voice_button.configure(
            state=(
                tk.DISABLED
                if normal_disabled
                else tk.NORMAL
            )
        )
        self.speak_checkbutton.configure(
            state=(
                tk.DISABLED
                if normal_disabled
                else tk.NORMAL
            )
        )

        continuous_disabled = (
            not self._enabled
            or self._continuous_stopping
            or (
                self._busy
                and not self._continuous_active
            )
        )
        self.continuous_button.configure(
            state=(
                tk.DISABLED
                if continuous_disabled
                else tk.NORMAL
            ),
            text=(
                "Encerrando voz..."
                if self._continuous_stopping
                else (
                    "Parar conversa"
                    if self._continuous_active
                    else "Conversa contínua"
                )
            ),
        )
