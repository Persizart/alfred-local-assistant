from __future__ import annotations

import json
import tkinter as tk
from datetime import datetime
from tkinter import messagebox, simpledialog, ttk
from typing import Any, Callable

from desktop.preferences import (
    DesktopPreferences,
    DesktopPreferencesStore,
)


def _format_timestamp(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone()
        return parsed.strftime("%d/%m/%Y %H:%M:%S")
    except ValueError:
        return text


class PermissionsPage(ttk.Frame):
    """Central real de autorizações do Core, tarefas e processos."""

    def __init__(self, master: tk.Misc, api_client: Any, worker: Any) -> None:
        super().__init__(master, padding=18)
        self.api_client = api_client
        self.worker = worker
        self.items: dict[str, dict[str, Any]] = {}
        self._loading = False
        self._refresh_job: str | None = None
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Autorizações", font=("Segoe UI Semibold", 18)).grid(
            row=0, column=0, sticky="w"
        )
        self.refresh_button = ttk.Button(header, text="Atualizar", command=self.refresh)
        self.refresh_button.grid(row=0, column=1, sticky="e")

        self.info = tk.StringVar(value="Carregando autorizações pendentes...")
        ttk.Label(
            self,
            textvariable=self.info,
            wraplength=820,
        ).grid(row=1, column=0, sticky="w", pady=(5, 12))

        table = ttk.Frame(self)
        table.grid(row=2, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table,
            columns=("kind", "action", "risk", "reason", "task", "created"),
            show="headings",
            selectmode="browse",
        )
        headings = {
            "kind": "Origem",
            "action": "Ação",
            "risk": "Risco",
            "reason": "Motivo",
            "task": "Tarefa",
            "created": "Solicitada em",
        }
        widths = {"kind": 95, "action": 150, "risk": 80, "reason": 300, "task": 140, "created": 145}
        for name, label in headings.items():
            self.tree.heading(name, text=label)
            self.tree.column(name, width=widths[name], stretch=name == "reason")
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", lambda _: self._update_buttons())
        self.tree.bind("<Double-1>", lambda _: self._show_details())
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)

        actions = ttk.Frame(self)
        actions.grid(row=3, column=0, sticky="e", pady=(12, 0))
        self.details_button = ttk.Button(actions, text="Detalhes", command=self._show_details)
        self.details_button.grid(row=0, column=0, padx=(0, 8))
        self.deny_button = ttk.Button(actions, text="Negar", command=self._deny)
        self.deny_button.grid(row=0, column=1, padx=(0, 8))
        self.approve_button = ttk.Button(
            actions, text="Aprovar", command=self._approve, style="Primary.TButton"
        )
        self.approve_button.grid(row=0, column=2)
        self._update_buttons()
        self.after(250, self.refresh)

    def refresh(self) -> None:
        if self._loading:
            return
        self._submit(self.api_client.list_authorizations, "Atualizando autorizações...", self._loaded)

    def handle_api_event(self, event_type: str, data: dict[str, Any] | None = None) -> None:
        if not (
            event_type.startswith("authorization.")
            or event_type == "process.authorization_required"
            or event_type in {"task.execution_finished", "task.approved", "task.denied"}
        ):
            return
        payload = data if isinstance(data, dict) else {}
        action = str(payload.get("action") or payload.get("process_name") or "ação")
        self.info.set(f"Atualização de autorização: {action}")
        if self._refresh_job is not None:
            try:
                self.after_cancel(self._refresh_job)
            except tk.TclError:
                pass
        self._refresh_job = self.after(200, self.refresh)

    def _loaded(self, payload: object) -> None:
        if not isinstance(payload, dict) or not isinstance(payload.get("authorizations"), list):
            raise ValueError("A API retornou autorizações inválidas.")
        selected = self._selected_id()
        self.items.clear()
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        for item in payload["authorizations"]:
            if not isinstance(item, dict):
                continue
            authorization_id = str(item.get("authorization_id") or "").strip()
            if not authorization_id:
                continue
            self.items[authorization_id] = item
            self.tree.insert(
                "",
                "end",
                iid=authorization_id,
                values=(
                    item.get("kind") or "-",
                    item.get("action") or "-",
                    item.get("risk_level") or "-",
                    item.get("reason") or "-",
                    item.get("task_id") or "-",
                    _format_timestamp(item.get("created_at")),
                ),
            )
        if selected and selected in self.items:
            self.tree.selection_set(selected)
        self.info.set(
            f"{len(self.items)} autorização(ões) pendente(s)."
            if self.items
            else "Nenhuma autorização pendente."
        )
        self._update_buttons()

    def _selected_id(self) -> str | None:
        selection = self.tree.selection()
        return str(selection[0]) if selection else None

    def _selected(self) -> dict[str, Any] | None:
        selected = self._selected_id()
        return self.items.get(selected) if selected else None

    def _approve(self) -> None:
        authorization_id = self._selected_id()
        item = self._selected()
        if not authorization_id or item is None:
            return
        arguments = json.dumps(item.get("arguments") or {}, ensure_ascii=False, indent=2)
        confirmed = messagebox.askyesno(
            "Aprovar autorização",
            f"Ação: {item.get('action')}\nRisco: {item.get('risk_level')}\n"
            f"Motivo: {item.get('reason')}\n\nArgumentos:\n{arguments}\n\nAprovar?",
            parent=self,
        )
        if not confirmed:
            return
        self._submit(
            lambda: self.api_client.approve_authorization(authorization_id),
            "Aprovando autorização...",
            lambda _: self._resolved("Autorização aprovada."),
        )

    def _deny(self) -> None:
        authorization_id = self._selected_id()
        if not authorization_id:
            return
        reason = simpledialog.askstring(
            "Negar autorização",
            "Motivo da negativa:",
            initialvalue="Negada pelo usuário no Alfred Desktop.",
            parent=self,
        )
        if reason is None or not reason.strip():
            return
        self._submit(
            lambda: self.api_client.deny_authorization(authorization_id, reason=reason.strip()),
            "Negando autorização...",
            lambda _: self._resolved("Autorização negada."),
        )

    def _resolved(self, message: str) -> None:
        self.info.set(message)
        self.after(100, self.refresh)

    def _show_details(self) -> None:
        item = self._selected()
        if item is None:
            return
        window = tk.Toplevel(self)
        window.title("Detalhes da autorização")
        window.geometry("720x520")
        text = tk.Text(window, wrap=tk.WORD, font=("Consolas", 10), padx=12, pady=12)
        text.pack(fill=tk.BOTH, expand=True)
        text.insert("1.0", json.dumps(item, ensure_ascii=False, indent=2, default=str))
        text.configure(state=tk.DISABLED)

    def _submit(self, function: Any, status: str, on_success: Any) -> None:
        if self._loading:
            return
        self._loading = True
        self.info.set(status)
        self._update_buttons()
        self.worker.submit(
            function,
            on_success=on_success,
            on_error=self._failed,
            on_finally=self._finished,
        )

    def _failed(self, error: Exception) -> None:
        self.info.set(f"Erro: {error}")
        messagebox.showerror("Autorizações", str(error), parent=self)

    def _finished(self) -> None:
        self._loading = False
        self._update_buttons()

    def _update_buttons(self) -> None:
        state = tk.NORMAL if self._selected() is not None and not self._loading else tk.DISABLED
        for button in (self.details_button, self.deny_button, self.approve_button):
            button.configure(state=state)
        self.refresh_button.configure(state=tk.DISABLED if self._loading else tk.NORMAL)


class HistoryPage(ttk.Frame):
    """Histórico agregado exclusivamente pela API local."""

    CATEGORY_VALUES = {
        "Tudo": "all",
        "Conversas": "conversation",
        "Memórias": "memory",
        "Tarefas": "tasks",
        "Auditoria": "audit",
    }

    def __init__(self, master: tk.Misc, api_client: Any, worker: Any) -> None:
        super().__init__(master, padding=18)
        self.api_client = api_client
        self.worker = worker
        self.items: list[dict[str, Any]] = []
        self._loading = False
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text="Histórico", font=("Segoe UI Semibold", 18)).grid(
            row=0, column=0, sticky="w"
        )
        self.refresh_button = ttk.Button(header, text="Atualizar", command=self.refresh)
        self.refresh_button.grid(row=0, column=1)

        filters = ttk.Frame(self)
        filters.grid(row=1, column=0, sticky="ew", pady=(10, 8))
        filters.columnconfigure(3, weight=1)
        ttk.Label(filters, text="Categoria:").grid(row=0, column=0, padx=(0, 6))
        self.category = tk.StringVar(value="Tudo")
        combo = ttk.Combobox(
            filters,
            textvariable=self.category,
            values=tuple(self.CATEGORY_VALUES),
            state="readonly",
            width=15,
        )
        combo.grid(row=0, column=1, padx=(0, 14))
        combo.bind("<<ComboboxSelected>>", lambda _: self.refresh())
        ttk.Label(filters, text="Pesquisar:").grid(row=0, column=2, padx=(0, 6))
        self.search = tk.StringVar()
        search_entry = ttk.Entry(filters, textvariable=self.search)
        search_entry.grid(row=0, column=3, sticky="ew")
        search_entry.bind("<KeyRelease>", lambda _: self._render())
        ttk.Button(filters, text="Limpar conversas", command=self._clear_conversation).grid(
            row=0, column=4, padx=(10, 0)
        )

        self.info = tk.StringVar(value="Carregando histórico...")
        ttk.Label(self, textvariable=self.info).grid(row=2, column=0, sticky="w", pady=(0, 8))

        table = ttk.Frame(self)
        table.grid(row=3, column=0, sticky="nsew")
        table.columnconfigure(0, weight=1)
        table.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            table,
            columns=("category", "date", "title", "content"),
            show="headings",
        )
        self.tree.heading("category", text="Categoria")
        self.tree.heading("date", text="Data")
        self.tree.heading("title", text="Tipo/Status")
        self.tree.heading("content", text="Conteúdo")
        self.tree.column("category", width=100, stretch=False)
        self.tree.column("date", width=150, stretch=False)
        self.tree.column("title", width=150, stretch=False)
        self.tree.column("content", width=520, stretch=True)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<Double-1>", lambda _: self._show_details())
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.after(300, self.refresh)

    def refresh(self) -> None:
        if self._loading:
            return
        category = self.CATEGORY_VALUES.get(self.category.get(), "all")
        self._loading = True
        self.info.set("Atualizando histórico pela API...")
        self.refresh_button.configure(state=tk.DISABLED)
        self.worker.submit(
            lambda: self.api_client.history(category=category, limit=500),
            on_success=self._loaded,
            on_error=self._failed,
            on_finally=self._finished,
        )

    def handle_api_event(self, event_type: str) -> None:
        if event_type.startswith(("chat.", "memory.", "task.", "authorization.")):
            self.after(300, self.refresh)

    def _loaded(self, payload: object) -> None:
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
            raise ValueError("A API retornou histórico inválido.")
        self.items = [item for item in payload["items"] if isinstance(item, dict)]
        self._render()

    def _render(self) -> None:
        query = self.search.get().strip().casefold()
        for iid in self.tree.get_children():
            self.tree.delete(iid)
        shown = 0
        for index, item in enumerate(self.items):
            searchable = " ".join(
                str(item.get(key) or "") for key in ("category", "title", "content")
            ).casefold()
            if query and query not in searchable:
                continue
            iid = f"history-{index}"
            self.tree.insert(
                "",
                "end",
                iid=iid,
                values=(
                    item.get("category") or "-",
                    _format_timestamp(item.get("created_at")),
                    item.get("title") or "-",
                    str(item.get("content") or "")[:1000],
                ),
            )
            shown += 1
        self.info.set(f"{shown} registro(s) exibido(s) pela API.")

    def _selected_item(self) -> dict[str, Any] | None:
        selection = self.tree.selection()
        if not selection:
            return None
        try:
            index = int(str(selection[0]).split("-", 1)[1])
        except (ValueError, IndexError):
            return None
        return self.items[index] if 0 <= index < len(self.items) else None

    def _show_details(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        window = tk.Toplevel(self)
        window.title("Detalhes do histórico")
        window.geometry("760x560")
        text = tk.Text(window, wrap=tk.WORD, font=("Consolas", 10), padx=12, pady=12)
        text.pack(fill=tk.BOTH, expand=True)
        text.insert("1.0", json.dumps(item, ensure_ascii=False, indent=2, default=str))
        text.configure(state=tk.DISABLED)

    def _clear_conversation(self) -> None:
        if not messagebox.askyesno(
            "Limpar conversas",
            "Apagar o histórico de conversa? Memórias, tarefas e auditoria serão preservadas.",
            parent=self,
        ):
            return
        self.worker.submit(
            self.api_client.clear_memory_messages,
            on_success=lambda _: self.after(100, self.refresh),
            on_error=self._failed,
        )

    def _failed(self, error: Exception) -> None:
        self.info.set(f"Erro: {error}")
        messagebox.showerror("Histórico", str(error), parent=self)

    def _finished(self) -> None:
        self._loading = False
        self.refresh_button.configure(state=tk.NORMAL)


class TasksPage(ttk.Frame):
    """Painel das tarefas persistidas pelo Core através da API local."""

    STATUS_LABELS = {
        "draft": "Rascunho",
        "ready": "Pronta",
        "running": "Executando",
        "paused": "Pausada",
        "completed": "Concluída",
        "failed": "Falhou",
        "cancelled": "Cancelada",
        "pending": "Pendente",
        "waiting_confirmation": "Aguardando autorização",
        "skipped": "Ignorada",
    }

    EVENT_LABELS = {
        "task.created": "Tarefa criada.",
        "task.execution_started": "Execução iniciada.",
        "task.execution_finished": "Execução atualizada.",
        "task.approved": "Autorização aprovada.",
        "task.denied": "Autorização negada.",
        "task.paused": "Tarefa pausada.",
        "task.resumed": "Tarefa retomada.",
        "task.cancelled": "Tarefa cancelada.",
        "task.recovered": "Recuperação processada.",
    }

    def __init__(
        self,
        master: tk.Misc,
        api_client: Any,
        worker: Any,
    ) -> None:
        super().__init__(master, padding=18)
        self.api_client = api_client
        self.worker = worker
        self.tasks: dict[str, dict[str, Any]] = {}
        self._loading = False
        self._event_refresh_job: str | None = None
        self._pending_selection: str | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        header = ttk.Frame(self)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)
        ttk.Label(
            header,
            text="Tarefas",
            font=("Segoe UI Semibold", 18),
        ).grid(row=0, column=0, sticky="w")
        self.refresh_button = ttk.Button(
            header,
            text="Atualizar",
            command=self.refresh,
        )
        self.refresh_button.grid(row=0, column=1, sticky="e")

        ttk.Label(
            self,
            text=(
                "Crie e acompanhe planos reais do Core. As tarefas desta tela "
                "são persistidas em data/tasks.db através da API local."
            ),
            wraplength=820,
        ).grid(row=1, column=0, sticky="w", pady=(4, 12))

        composer = ttk.Frame(self)
        composer.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        composer.columnconfigure(0, weight=1)
        self.task_text = tk.StringVar()
        self.task_entry = ttk.Entry(
            composer,
            textvariable=self.task_text,
        )
        self.task_entry.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        self.task_entry.bind("<Return>", lambda _: self._create())
        self.create_button = ttk.Button(
            composer,
            text="Criar plano",
            command=self._create,
            style="Primary.TButton",
        )
        self.create_button.grid(row=0, column=1)

        table_frame = ttk.Frame(self)
        table_frame.grid(row=3, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)

        self.tree = ttk.Treeview(
            table_frame,
            columns=("status", "request", "summary", "updated"),
            show="headings",
            selectmode="browse",
        )
        self.tree.heading("status", text="Status")
        self.tree.heading("request", text="Pedido")
        self.tree.heading("summary", text="Resumo")
        self.tree.heading("updated", text="Atualizada em")
        self.tree.column("status", width=110, stretch=False)
        self.tree.column("request", width=280, stretch=True)
        self.tree.column("summary", width=330, stretch=True)
        self.tree.column("updated", width=150, stretch=False)
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)
        self.tree.bind("<Double-1>", lambda _: self._show_details())

        scrollbar = ttk.Scrollbar(
            table_frame,
            orient="vertical",
            command=self.tree.yview,
        )
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)

        footer = ttk.Frame(self)
        footer.grid(row=4, column=0, sticky="ew", pady=(10, 0))
        footer.columnconfigure(0, weight=1)
        self.info = tk.StringVar(value="Carregando tarefas...")
        ttk.Label(footer, textvariable=self.info).grid(
            row=0, column=0, sticky="w", padx=(0, 12)
        )

        actions = ttk.Frame(footer)
        actions.grid(row=0, column=1, sticky="e")
        self.details_button = ttk.Button(
            actions,
            text="Detalhes",
            command=self._show_details,
        )
        self.details_button.grid(row=0, column=0, padx=(0, 6))
        self.execute_button = ttk.Button(
            actions,
            text="Executar/Continuar",
            command=self._execute,
        )
        self.execute_button.grid(row=0, column=1, padx=(0, 6))
        self.approve_button = ttk.Button(
            actions,
            text="Aprovar",
            command=self._approve,
        )
        self.approve_button.grid(row=0, column=2, padx=(0, 6))
        self.deny_button = ttk.Button(
            actions,
            text="Negar",
            command=self._deny,
        )
        self.deny_button.grid(row=0, column=3, padx=(0, 6))
        self.pause_button = ttk.Button(
            actions,
            text="Pausar",
            command=self._pause_or_resume,
        )
        self.pause_button.grid(row=0, column=4, padx=(0, 6))
        self.cancel_button = ttk.Button(
            actions,
            text="Cancelar",
            command=self._cancel,
        )
        self.cancel_button.grid(row=0, column=5, padx=(0, 6))
        self.recover_button = ttk.Button(
            actions,
            text="Recuperar",
            command=self._recover,
        )
        self.recover_button.grid(row=0, column=6)

        self._update_action_buttons()
        self.after(250, self.refresh)

    @staticmethod
    def _format_timestamp(value: Any) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone()
            return parsed.strftime("%d/%m/%Y %H:%M")
        except ValueError:
            return text

    @classmethod
    def _status_label(cls, value: Any) -> str:
        text = str(value or "").strip().casefold()
        return cls.STATUS_LABELS.get(text, text or "Desconhecido")

    def refresh(self) -> None:
        if self._loading:
            return
        self._submit(
            lambda: self.api_client.list_tasks(limit=500),
            status="Atualizando tarefas...",
            on_success=self._tasks_loaded,
        )

    def handle_api_event(
        self,
        event_type: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        if not event_type.startswith("task."):
            return

        payload = data if isinstance(data, dict) else {}
        task_id = str(payload.get("task_id") or "").strip()
        if task_id:
            self._pending_selection = task_id

        self.info.set(
            self.EVENT_LABELS.get(event_type, "Tarefa atualizada em tempo real.")
        )

        if self._event_refresh_job is not None:
            try:
                self.after_cancel(self._event_refresh_job)
            except tk.TclError:
                pass
        self._event_refresh_job = self.after(250, self._refresh_from_event)

    def _refresh_from_event(self) -> None:
        self._event_refresh_job = None
        self.refresh()

    def _create(self) -> None:
        request = self.task_text.get().strip()
        if not request or self._loading:
            return

        self._submit(
            lambda: self.api_client.create_task(request),
            status="Planejando e criando tarefa...",
            on_success=self._task_created,
        )

    def _task_created(self, payload: object) -> None:
        task_id = ""
        if isinstance(payload, dict):
            task = payload.get("task")
            if isinstance(task, dict):
                task_id = str(task.get("task_id") or "").strip()

        self.task_text.set("")
        self._pending_selection = task_id or None
        self.info.set("Tarefa criada no Core.")
        self.after(0, self.refresh)

    def _tasks_loaded(self, payload: object) -> None:
        if not isinstance(payload, dict):
            raise ValueError("A API retornou uma lista de tarefas inválida.")

        raw_tasks = payload.get("tasks")
        if not isinstance(raw_tasks, list):
            raise ValueError("A API não retornou o campo 'tasks'.")

        selected_before = self._selected_task_id()
        self.tasks.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)

        for raw_task in raw_tasks:
            if not isinstance(raw_task, dict):
                continue
            task_id = str(raw_task.get("task_id") or "").strip()
            if not task_id:
                continue

            self.tasks[task_id] = raw_task
            self.tree.insert(
                "",
                "end",
                iid=task_id,
                values=(
                    self._status_label(raw_task.get("status")),
                    str(raw_task.get("user_request") or ""),
                    str(raw_task.get("summary") or ""),
                    self._format_timestamp(raw_task.get("updated_at")),
                ),
            )

        count = len(self.tasks)
        self.info.set(
            f"{count} tarefa(s) carregada(s) do Core."
            if count
            else "Nenhuma tarefa persistida no Core."
        )

        desired = self._pending_selection or selected_before
        self._pending_selection = None
        if desired and desired in self.tasks:
            self.tree.selection_set(desired)
            self.tree.focus(desired)
            self.tree.see(desired)
        self._update_action_buttons()

    def _selected_task_id(self) -> str | None:
        selected = self.tree.selection()
        if not selected:
            return None
        task_id = str(selected[0]).strip()
        return task_id or None

    def _selected_task(self) -> dict[str, Any] | None:
        task_id = self._selected_task_id()
        if task_id is None:
            return None
        return self.tasks.get(task_id)

    def _selection_changed(self, _: tk.Event[Any] | None = None) -> None:
        self._update_action_buttons()

    def _update_action_buttons(self) -> None:
        task = self._selected_task()
        status = str(task.get("status") or "") if task else ""
        pending_permission = bool(
            task and task.get("pending_permission_request_id")
        )
        terminal = status in {"completed", "cancelled"}

        normal = tk.NORMAL if task and not self._loading else tk.DISABLED
        self.details_button.configure(state=normal)
        self.execute_button.configure(
            state=(
                tk.NORMAL
                if task and not self._loading and status in {"draft", "ready", "running"}
                else tk.DISABLED
            )
        )
        permission_state = (
            tk.NORMAL
            if task and not self._loading and pending_permission
            else tk.DISABLED
        )
        self.approve_button.configure(state=permission_state)
        self.deny_button.configure(state=permission_state)
        self.pause_button.configure(
            text="Retomar" if status == "paused" else "Pausar",
            state=(
                tk.NORMAL
                if task and not self._loading and status in {"running", "paused"}
                else tk.DISABLED
            ),
        )
        self.cancel_button.configure(
            state=(
                tk.NORMAL
                if task and not self._loading and not terminal
                else tk.DISABLED
            )
        )
        self.recover_button.configure(
            state=(
                tk.NORMAL
                if task and not self._loading and status in {"failed", "running", "paused"}
                else tk.DISABLED
            )
        )
        self.refresh_button.configure(
            state=tk.DISABLED if self._loading else tk.NORMAL
        )
        self.create_button.configure(
            state=tk.DISABLED if self._loading else tk.NORMAL
        )
        self.task_entry.configure(
            state=tk.DISABLED if self._loading else tk.NORMAL
        )

    def _execute(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.execute_task(task_id, until_blocked=True),
            status="Executando tarefa até o próximo bloqueio...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Execução da tarefa processada."
            ),
        )

    def _approve(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        confirmed = messagebox.askyesno(
            "Aprovar tarefa",
            "Aprovar a ação sensível pendente desta tarefa?",
            parent=self,
        )
        if not confirmed:
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.approve_task(task_id),
            status="Aprovando autorização...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Autorização aprovada."
            ),
        )

    def _deny(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        reason = simpledialog.askstring(
            "Negar autorização",
            "Informe o motivo da negativa:",
            parent=self,
            initialvalue="Negada pelo usuário no Alfred Desktop.",
        )
        if reason is None or not reason.strip():
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.deny_task(task_id, reason=reason.strip()),
            status="Negando autorização...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Autorização negada."
            ),
        )

    def _pause_or_resume(self) -> None:
        task = self._selected_task()
        task_id = self._selected_task_id()
        if task is None or task_id is None:
            return
        paused = str(task.get("status") or "") == "paused"
        operation = (
            (lambda: self.api_client.resume_task(task_id))
            if paused
            else (lambda: self.api_client.pause_task(task_id))
        )
        self._pending_selection = task_id
        self._submit(
            operation,
            status="Retomando tarefa..." if paused else "Pausando tarefa...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Tarefa retomada." if paused else "Tarefa pausada."
            ),
        )

    def _cancel(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        confirmed = messagebox.askyesno(
            "Cancelar tarefa",
            "Cancelar esta tarefa? O histórico será preservado.",
            parent=self,
        )
        if not confirmed:
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.cancel_task(
                task_id,
                reason="Cancelada pelo usuário no Alfred Desktop.",
            ),
            status="Cancelando tarefa...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Tarefa cancelada."
            ),
        )

    def _recover(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.recover_task(task_id),
            status="Recuperando tarefa...",
            on_success=lambda _: self._operation_succeeded(
                task_id, "Recuperação processada."
            ),
        )

    def _operation_succeeded(self, task_id: str, message: str) -> None:
        self._pending_selection = task_id
        self.info.set(message)
        self.after(0, self.refresh)

    def _show_details(self) -> None:
        task_id = self._selected_task_id()
        if task_id is None:
            return
        self._pending_selection = task_id
        self._submit(
            lambda: self.api_client.get_task(task_id),
            status="Carregando detalhes da tarefa...",
            on_success=self._details_loaded,
        )

    def _details_loaded(self, payload: object) -> None:
        if not isinstance(payload, dict) or not isinstance(payload.get("task"), dict):
            raise ValueError("A API retornou detalhes de tarefa inválidos.")
        task = payload["task"]
        plan = task.get("plan") if isinstance(task.get("plan"), dict) else {}
        steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
        events = task.get("events") if isinstance(task.get("events"), list) else []

        window = tk.Toplevel(self)
        window.title("Detalhes da tarefa")
        window.geometry("900x650")
        window.minsize(720, 480)
        window.transient(self.winfo_toplevel())

        text = tk.Text(
            window,
            wrap=tk.WORD,
            font=("Consolas", 10),
            padx=14,
            pady=12,
        )
        text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar = ttk.Scrollbar(window, orient="vertical", command=text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text.configure(yscrollcommand=scrollbar.set)

        completed = sum(
            1
            for step in steps
            if isinstance(step, dict) and step.get("status") == "completed"
        )
        lines = [
            f"Tarefa: {task.get('task_id', '-')}",
            f"Plano: {plan.get('plan_id', '-')}",
            f"Status: {self._status_label(plan.get('status'))}",
            f"Pedido: {plan.get('user_request', '-')}",
            f"Resumo: {plan.get('summary', '-')}",
            f"Progresso: {completed}/{len(steps)}",
            f"Criada em: {self._format_timestamp(task.get('created_at'))}",
            f"Atualizada em: {self._format_timestamp(task.get('updated_at'))}",
            f"Permissão pendente: {task.get('pending_permission_request_id') or '-'}",
            "",
            "ETAPAS",
            "------",
        ]
        for index, step in enumerate(steps, start=1):
            if not isinstance(step, dict):
                continue
            lines.extend(
                [
                    f"{index}. {step.get('title') or step.get('action') or 'Etapa'}",
                    f"   Status: {self._status_label(step.get('status'))}",
                    f"   Ação: {step.get('action') or '-'}",
                    f"   Agente: {step.get('agent') or '-'}",
                    f"   Risco: {step.get('risk_level') or '-'}",
                    f"   Confirmação: {'sim' if step.get('requires_confirmation') else 'não'}",
                    f"   Erro: {step.get('error') or '-'}",
                    "",
                ]
            )

        lines.extend(["EVENTOS RECENTES", "---------------"])
        for event in events[-20:]:
            if not isinstance(event, dict):
                continue
            lines.append(
                f"{self._format_timestamp(event.get('created_at'))} • "
                f"{event.get('event_type', '-')}: {event.get('message', '')}"
            )

        text.insert("1.0", "\n".join(lines))
        text.configure(state=tk.DISABLED)
        self.info.set("Detalhes carregados.")

    def _submit(
        self,
        function: Any,
        *,
        status: str,
        on_success: Any,
    ) -> None:
        if self._loading:
            return
        self._loading = True
        self.info.set(status)
        self._update_action_buttons()
        try:
            self.worker.submit(
                function,
                on_success=on_success,
                on_error=self._operation_failed,
                on_finally=self._operation_finished,
            )
        except Exception as error:
            self._loading = False
            self._operation_failed(error)
            self._update_action_buttons()

    def _operation_failed(self, error: Exception) -> None:
        self.info.set(f"Erro: {error}")
        messagebox.showerror(
            "Tarefas do Alfred",
            str(error),
            parent=self,
        )

    def _operation_finished(self) -> None:
        self._loading = False
        self._update_action_buttons()





class SettingsPage(ttk.Frame):
    """Configurações locais aplicadas ao Desktop e preferências reais da API."""

    def __init__(
        self,
        master: tk.Misc,
        api_client: Any,
        worker: Any,
        settings: Any,
        *,
        on_apply: Callable[[DesktopPreferences], None] | None = None,
    ) -> None:
        super().__init__(master, padding=18)
        self.api_client = api_client
        self.worker = worker
        self.settings = settings
        self.on_apply = on_apply
        self.store = DesktopPreferencesStore()
        self.preferences = self.store.load()
        self._loading = False
        self._provider_order: list[str] = []
        self.columnconfigure(0, weight=1)

        ttk.Label(self, text="Configurações", font=("Segoe UI Semibold", 18)).grid(
            row=0, column=0, sticky="w"
        )
        self.info = tk.StringVar(value="Carregando configurações reais da API...")
        ttk.Label(self, textvariable=self.info).grid(row=1, column=0, sticky="w", pady=(4, 12))

        backend = ttk.LabelFrame(self, text="Backend e operação", padding=14)
        backend.grid(row=2, column=0, sticky="ew")
        backend.columnconfigure(1, weight=1)
        ttk.Label(backend, text="Modo de operação").grid(row=0, column=0, sticky="w", pady=5)
        self.mode = tk.StringVar(value="auto")
        ttk.Combobox(
            backend,
            textvariable=self.mode,
            values=("auto", "offline", "online"),
            state="readonly",
            width=20,
        ).grid(row=0, column=1, sticky="w", padx=(15, 0), pady=5)

        ttk.Label(backend, text="Ordem dos provedores").grid(row=1, column=0, sticky="nw", pady=5)
        provider_frame = ttk.Frame(backend)
        provider_frame.grid(row=1, column=1, sticky="ew", padx=(15, 0), pady=5)
        provider_frame.columnconfigure(0, weight=1)
        self.providers = tk.Listbox(provider_frame, height=3, exportselection=False)
        self.providers.grid(row=0, column=0, rowspan=2, sticky="ew")
        ttk.Button(provider_frame, text="▲", width=3, command=lambda: self._move_provider(-1)).grid(
            row=0, column=1, padx=(6, 0)
        )
        ttk.Button(provider_frame, text="▼", width=3, command=lambda: self._move_provider(1)).grid(
            row=1, column=1, padx=(6, 0)
        )

        self.model_info = tk.StringVar(value=f"Modelo padrão: {getattr(settings, 'model_name', '-')}")
        ttk.Label(backend, textvariable=self.model_info, wraplength=650).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

        desktop = ttk.LabelFrame(self, text="Desktop e voz", padding=14)
        desktop.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self.variables = {
            "start_minimized": tk.BooleanVar(value=self.preferences.start_minimized),
            "minimize_to_tray": tk.BooleanVar(value=self.preferences.minimize_to_tray),
            "show_system_messages": tk.BooleanVar(value=self.preferences.show_system_messages),
            "voice_enabled": tk.BooleanVar(value=self.preferences.voice_enabled),
            "continuous_voice_enabled": tk.BooleanVar(value=self.preferences.continuous_voice_enabled),
            "require_wake_word": tk.BooleanVar(value=self.preferences.require_wake_word),
            "speak_responses": tk.BooleanVar(value=self.preferences.speak_responses),
        }
        labels = {
            "start_minimized": "Iniciar minimizado",
            "minimize_to_tray": "Minimizar para a bandeja ao fechar",
            "show_system_messages": "Exibir mensagens de sistema no chat",
            "voice_enabled": "Ativar microfone e voz",
            "continuous_voice_enabled": "Permitir conversa contínua",
            "require_wake_word": "Exigir a palavra ‘Alfred’ na conversa contínua",
            "speak_responses": "Falar respostas da conversa contínua",
        }
        for row, (key, label) in enumerate(labels.items()):
            ttk.Checkbutton(desktop, text=label, variable=self.variables[key]).grid(
                row=row, column=0, sticky="w", pady=4
            )

        interval = ttk.Frame(desktop)
        interval.grid(row=len(labels), column=0, sticky="w", pady=(8, 0))
        ttk.Label(interval, text="Atualizar indicadores a cada").grid(row=0, column=0)
        self.status_interval = tk.IntVar(value=self.preferences.status_refresh_seconds)
        ttk.Spinbox(interval, from_=2, to=60, textvariable=self.status_interval, width=5).grid(
            row=0, column=1, padx=6
        )
        ttk.Label(interval, text="segundos").grid(row=0, column=2)

        actions = ttk.Frame(self)
        actions.grid(row=4, column=0, sticky="e", pady=(14, 0))
        ttk.Button(actions, text="Recarregar", command=self.refresh).grid(row=0, column=0, padx=(0, 8))
        self.save_button = ttk.Button(
            actions,
            text="Aplicar configurações",
            command=self._save,
            style="Primary.TButton",
        )
        self.save_button.grid(row=0, column=1)
        self.after(350, self.refresh)

    def refresh(self) -> None:
        if self._loading:
            return
        self._loading = True
        self.info.set("Carregando configurações da API...")
        self.worker.submit(
            self.api_client.runtime_settings,
            on_success=self._loaded,
            on_error=self._failed,
            on_finally=self._finished,
        )

    def _loaded(self, payload: object) -> None:
        if not isinstance(payload, dict):
            raise ValueError("A API retornou configurações inválidas.")
        self.mode.set(str(payload.get("mode_preference") or "auto"))
        raw_order = payload.get("provider_order")
        self._provider_order = [str(item) for item in raw_order] if isinstance(raw_order, list) else []
        self._render_providers()
        models = payload.get("models") if isinstance(payload.get("models"), dict) else {}
        self.model_info.set(
            "Modelos configurados: "
            + ", ".join(f"{provider}={model}" for provider, model in models.items())
            + ". Alterações de nomes/URLs exigem reiniciar a API."
        )
        self.info.set("Configurações carregadas.")

    def _render_providers(self) -> None:
        self.providers.delete(0, tk.END)
        for provider in self._provider_order:
            self.providers.insert(tk.END, provider)

    def _move_provider(self, delta: int) -> None:
        selection = self.providers.curselection()
        if not selection:
            return
        index = int(selection[0])
        target = index + delta
        if target < 0 or target >= len(self._provider_order):
            return
        self._provider_order[index], self._provider_order[target] = (
            self._provider_order[target], self._provider_order[index]
        )
        self._render_providers()
        self.providers.selection_set(target)

    def _collect_preferences(self) -> DesktopPreferences:
        return DesktopPreferences(
            start_minimized=self.variables["start_minimized"].get(),
            minimize_to_tray=self.variables["minimize_to_tray"].get(),
            show_system_messages=self.variables["show_system_messages"].get(),
            voice_enabled=self.variables["voice_enabled"].get(),
            continuous_voice_enabled=self.variables["continuous_voice_enabled"].get(),
            require_wake_word=self.variables["require_wake_word"].get(),
            speak_responses=self.variables["speak_responses"].get(),
            status_refresh_seconds=max(2, min(60, int(self.status_interval.get()))),
        )

    def _save(self) -> None:
        if self._loading:
            return
        preferences = self._collect_preferences()
        provider_order = list(self._provider_order)
        mode = self.mode.get().strip().casefold()

        def operation() -> dict[str, Any]:
            result = self.api_client.update_runtime_settings(
                mode_preference=mode,
                provider_order=provider_order,
            )
            self.store.save(preferences)
            return result

        self._loading = True
        self.save_button.configure(state=tk.DISABLED)
        self.info.set("Aplicando configurações no Desktop e na API...")
        self.worker.submit(
            operation,
            on_success=lambda result: self._saved(result, preferences),
            on_error=self._failed,
            on_finally=self._finished,
        )

    def _saved(self, result: object, preferences: DesktopPreferences) -> None:
        del result
        self.preferences = preferences
        if self.on_apply is not None:
            self.on_apply(preferences)
        self.info.set("Configurações aplicadas e persistidas.")
        messagebox.showinfo(
            "Configurações",
            "Configurações aplicadas. Apenas nomes/URLs de modelos exigem reiniciar a API.",
            parent=self,
        )

    def _failed(self, error: Exception) -> None:
        self.info.set(f"Erro: {error}")
        messagebox.showerror("Configurações", str(error), parent=self)

    def _finished(self) -> None:
        self._loading = False
        self.save_button.configure(state=tk.NORMAL)
