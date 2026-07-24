from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

from desktop.models import ChatMessage, ChatRole


class ChatView(ttk.Frame):
    """Área de histórico do chat com estilos separados por remetente."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, padding=(12, 8))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.text = ScrolledText(
            self,
            wrap=tk.WORD,
            state=tk.DISABLED,
            borderwidth=0,
            padx=16,
            pady=14,
            font=("Segoe UI", 11),
            undo=False,
        )
        self.text.grid(row=0, column=0, sticky="nsew")

        self.text.tag_configure(
            "user_header",
            font=("Segoe UI Semibold", 10),
            foreground="#2563eb",
            spacing1=10,
            spacing3=3,
        )
        self.text.tag_configure(
            "assistant_header",
            font=("Segoe UI Semibold", 10),
            foreground="#059669",
            spacing1=10,
            spacing3=3,
        )
        self.text.tag_configure(
            "system_header",
            font=("Segoe UI Semibold", 10),
            foreground="#6b7280",
            spacing1=10,
            spacing3=3,
        )
        self.text.tag_configure(
            "message",
            font=("Segoe UI", 11),
            lmargin1=8,
            lmargin2=8,
            rmargin=8,
            spacing3=8,
        )
        self.text.tag_configure(
            "error",
            foreground="#b91c1c",
        )

    def append(self, message: ChatMessage) -> None:
        content = message.content.strip()
        if not content:
            return

        labels = {
            ChatRole.USER: ("Você", "user_header"),
            ChatRole.ASSISTANT: ("Alfred", "assistant_header"),
            ChatRole.SYSTEM: ("Sistema", "system_header"),
        }
        label, header_tag = labels[message.role]

        self.text.configure(state=tk.NORMAL)
        self.text.insert(tk.END, f"{label}\n", header_tag)

        body_tags = ("message",)
        if message.role is ChatRole.SYSTEM and content.startswith("Erro:"):
            body_tags = ("message", "error")

        self.text.insert(tk.END, f"{content}\n", body_tags)
        self.text.configure(state=tk.DISABLED)
        self.text.see(tk.END)

    def append_user(self, content: str) -> None:
        self.append(ChatMessage(ChatRole.USER, content))

    def append_assistant(self, content: str) -> None:
        self.append(ChatMessage(ChatRole.ASSISTANT, content))

    def append_system(self, content: str) -> None:
        self.append(ChatMessage(ChatRole.SYSTEM, content))

    def clear(self) -> None:
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.configure(state=tk.DISABLED)