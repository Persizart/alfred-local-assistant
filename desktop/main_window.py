from __future__ import annotations

import queue
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable

from app.config import Settings
from desktop.api_client import AlfredAPIClient
from desktop.event_client import (
    AlfredEvent,
    AlfredEventClient,
    EventConnectionState,
)
from desktop.advanced_pages import (
    HistoryPage,
    PermissionsPage,
    SettingsPage,
    TasksPage,
)
from desktop.chat_view import ChatView
from desktop.models import DesktopStatus
from desktop.preferences import DesktopPreferences, DesktopPreferencesStore
from desktop.tray import TrayController
from desktop.voice_controls import VoiceControls
from desktop.worker import BackgroundWorker
from voice import (
    BargeInConfig,
    ContinuousVoiceConfig,
    ContinuousVoiceController,
    ContinuousVoiceState,
    VoiceTurnResult,
    create_default_voice_service,
)


class AlfredDesktop:
    """Janela principal do Alfred Desktop com voz avançada."""

    WORKER_POLL_INTERVAL_MS = 40

    def __init__(
        self,
        root: tk.Tk,
        settings: Settings,
    ) -> None:
        self.root = root
        self.settings = settings
        self.preferences_store = DesktopPreferencesStore()
        self.preferences = self.preferences_store.load()
        # Chat digitado, voz simples e conversa contínua usam a API local.
        # O Desktop não instancia nem acessa o orchestrator diretamente.
        self.api_client = AlfredAPIClient()
        self.event_client = AlfredEventClient(
            self.api_client,
            on_event=self._api_event_callback,
            on_state=self._api_event_state_callback,
            on_error=self._api_event_error_callback,
        )
        self.voice = create_default_voice_service()
        self.worker = BackgroundWorker()
        self._ui_callback_queue: queue.Queue[
            Callable[[], None]
        ] = queue.Queue()

        self._busy = False
        self._closing = False
        self._destroyed = False
        self._continuous_active = False
        self._continuous_stopping = False

        self.continuous_voice = ContinuousVoiceController(
            self.voice,
            self.api_client.ask,
            config=ContinuousVoiceConfig(
                require_wake_word=True,
                active_window_seconds=30.0,
                speak_responses=self.preferences.speak_responses,
                barge_in_enabled=True,
            ),
            barge_in_config=BargeInConfig(
                grace_seconds=0.5,
                threshold=0.008,
                active_blocks_required=2,
            ),
            on_state=self._continuous_state_callback,
            on_result=self._continuous_result_callback,
            on_error=self._continuous_error_callback,
        )

        self._configure_window()
        self._build_interface()
        self.tray = TrayController(
            on_open=lambda: self._schedule_ui(self._show_window),
            on_toggle_voice=lambda: self._schedule_ui(self._toggle_continuous_voice),
            on_exit=lambda: self._schedule_ui(lambda: self._request_close(force=True)),
        )
        self.tray.start()
        self.root.protocol(
            "WM_DELETE_WINDOW",
            self._handle_window_close,
        )
        self.root.bind(
            "<Control-l>",
            self._clear_shortcut,
        )
        self.root.after(
            100,
            self.input_text.focus_set,
        )
        self.root.after(
            self.WORKER_POLL_INTERVAL_MS,
            self._poll_worker,
        )
        self.event_client.start()
        self._status_refresh_job: str | None = None
        self.worker.submit(
            self._load_backend_snapshot,
            on_success=self._backend_snapshot_ready,
            on_error=self._backend_snapshot_failed,
            on_finally=self._schedule_status_refresh,
        )
        self._apply_preferences(self.preferences, initial=True)

        if self.preferences.show_system_messages:
            self.chat_view.append_system(
                "Alfred Desktop iniciado. Digite uma mensagem, "
                "use Falar ou inicie a conversa contínua."
            )

    def _configure_window(
        self,
    ) -> None:
        self.root.title(
            f"{self.settings.app_name} Desktop"
        )
        self.root.geometry(
            "920x680"
        )
        self.root.minsize(
            720,
            520,
        )

        style = ttk.Style(
            self.root
        )
        if "vista" in style.theme_names():
            style.theme_use(
                "vista"
            )

        style.configure(
            "Header.TLabel",
            font=(
                "Segoe UI Semibold",
                18,
            ),
        )
        style.configure(
            "Subtitle.TLabel",
            font=(
                "Segoe UI",
                10,
            ),
        )
        style.configure(
            "Primary.TButton",
            font=(
                "Segoe UI Semibold",
                10,
            ),
        )

    def _build_interface(
        self,
    ) -> None:
        container = ttk.Frame(self.root, padding=10)
        container.grid(row=0, column=0, sticky="nsew")
        container.columnconfigure(0, weight=1)
        container.rowconfigure(1, weight=1)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        header = ttk.Frame(container, padding=(8, 4, 8, 8))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        ttk.Label(
            header,
            text=self.settings.app_name,
            style="Header.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text=f"Assistente local • {self.settings.model_name}",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w")

        self.clear_button = ttk.Button(
            header,
            text="Limpar conversa",
            command=self._clear_conversation,
        )
        self.clear_button.grid(row=0, column=1, rowspan=2, sticky="e")

        self.notebook = ttk.Notebook(container)
        self.notebook.grid(row=1, column=0, sticky="nsew")

        chat_page = ttk.Frame(self.notebook, padding=4)
        chat_page.columnconfigure(0, weight=1)
        chat_page.rowconfigure(0, weight=1)
        self.notebook.add(chat_page, text="  Chat  ")

        self.chat_view = ChatView(chat_page)
        self.chat_view.grid(row=0, column=0, sticky="nsew")

        composer = ttk.Frame(chat_page, padding=(12, 10, 12, 6))
        composer.grid(row=1, column=0, sticky="ew")
        composer.columnconfigure(0, weight=1)

        self.input_text = tk.Text(
            composer,
            height=4,
            wrap=tk.WORD,
            font=("Segoe UI", 11),
            padx=10,
            pady=8,
        )
        self.input_text.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        self.input_text.bind("<Return>", self._handle_enter)

        self.send_button = ttk.Button(
            composer,
            text="Enviar",
            command=self._send_typed_message,
            style="Primary.TButton",
            width=12,
        )
        self.send_button.grid(row=0, column=1, sticky="ns")

        self.voice_controls = VoiceControls(
            composer,
            on_voice=self._start_voice_turn,
            on_continuous_voice=self._toggle_continuous_voice,
        )
        self.voice_controls.grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0)
        )

        self.permissions_page = PermissionsPage(
            self.notebook,
            self.api_client,
            self.worker,
        )
        self.history_page = HistoryPage(
            self.notebook,
            self.api_client,
            self.worker,
        )
        self.tasks_page = TasksPage(
            self.notebook,
            self.api_client,
            self.worker,
        )
        self.settings_page = SettingsPage(
            self.notebook,
            self.api_client,
            self.worker,
            self.settings,
            on_apply=self._apply_preferences,
        )
        self.notebook.add(self.permissions_page, text="  Autorizações  ")
        self.notebook.add(self.history_page, text="  Histórico  ")
        self.notebook.add(self.tasks_page, text="  Tarefas  ")
        self.notebook.add(self.settings_page, text="  Configurações  ")

        status = ttk.Frame(container, padding=(8, 7, 8, 0))
        status.grid(row=2, column=0, sticky="ew")
        status.columnconfigure(7, weight=1)
        self.api_status = tk.StringVar(value="API: conectando...")
        self.model_status = tk.StringVar(value=f"Modelo: {self.settings.model_name}")
        self.internet_status = tk.StringVar(value="Internet: verificando...")
        self.microphone_status = tk.StringVar(value="Microfone: pronto")
        self.activity_status = tk.StringVar(value="Atividade: Pronto")
        self.authorization_status = tk.StringVar(value="Autorizações: 0")
        self.resource_status = tk.StringVar(value="API: CPU 0% • RAM 0 MB")
        ttk.Label(status, textvariable=self.api_status).grid(row=0, column=0, padx=(0, 18))
        ttk.Label(status, textvariable=self.model_status).grid(row=0, column=1, padx=(0, 18))
        ttk.Label(status, textvariable=self.internet_status).grid(row=0, column=2, padx=(0, 18))
        ttk.Label(status, textvariable=self.microphone_status).grid(row=0, column=3, padx=(0, 18))
        ttk.Label(status, textvariable=self.activity_status).grid(row=0, column=4, padx=(0, 18), sticky="w")
        ttk.Label(status, textvariable=self.authorization_status).grid(row=0, column=5, padx=(0, 18), sticky="w")
        ttk.Label(status, textvariable=self.resource_status).grid(row=0, column=6, sticky="w")

    def _load_backend_snapshot(self) -> dict[str, Any]:
        return {
            "health": self.api_client.health(),
            "providers": self.api_client.provider_status(force=False),
            "mode": self.api_client.mode_status(force_check=False),
            "runtime": self.api_client.runtime_status(),
        }

    def _backend_snapshot_ready(self, result: object) -> None:
        if self._closing or not isinstance(result, dict):
            return

        health = result.get("health")
        providers = result.get("providers")
        mode = result.get("mode")
        runtime = result.get("runtime")

        if isinstance(health, dict):
            model = str(health.get("model") or "").strip()
            if model:
                self.model_status.set(f"Modelo: {model}")

        if isinstance(providers, dict):
            route_report = str(providers.get("last_route") or "")
            for line in route_report.splitlines():
                if line.casefold().startswith("selecionado:"):
                    selected = line.split(":", 1)[1].strip()
                    if selected:
                        self.model_status.set(f"Modelo: {selected}")
                    break

        if isinstance(mode, dict):
            self._apply_mode_status(mode)
        if isinstance(runtime, dict):
            self._apply_runtime_status(runtime)

    def _apply_runtime_status(self, data: dict[str, Any]) -> None:
        route = str(data.get("provider_route") or "").strip()
        model = str(data.get("model") or "").strip()
        self.model_status.set(f"Modelo: {route or model or 'desconhecido'}")
        pending = int(data.get("pending_authorizations") or 0)
        self.authorization_status.set(f"Autorizações: {pending}")
        process = data.get("process") if isinstance(data.get("process"), dict) else {}
        cpu = float(process.get("cpu_percent") or 0.0)
        memory_mb = int(process.get("memory_bytes") or 0) / (1024 * 1024)
        self.resource_status.set(f"API: CPU {cpu:.1f}% • RAM {memory_mb:.0f} MB")
        mode = data.get("mode")
        if isinstance(mode, dict):
            self._apply_mode_status(mode)

    def _schedule_status_refresh(self) -> None:
        if self._closing or self._destroyed:
            return
        if self._status_refresh_job is not None:
            try:
                self.root.after_cancel(self._status_refresh_job)
            except tk.TclError:
                pass
        delay = max(2, self.preferences.status_refresh_seconds) * 1000
        self._status_refresh_job = self.root.after(delay, self._refresh_status_snapshot)

    def _refresh_status_snapshot(self) -> None:
        self._status_refresh_job = None
        if self._closing:
            return
        try:
            self.worker.submit(
                self._load_backend_snapshot,
                on_success=self._backend_snapshot_ready,
                on_error=self._backend_snapshot_failed,
                on_finally=self._schedule_status_refresh,
            )
        except Exception:
            self._schedule_status_refresh()

    def _show_window(self) -> None:
        if self._closing:
            return
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self.root.focus_force()

    def _hide_to_tray(self) -> None:
        if self.tray.available:
            self.root.withdraw()
            self.tray.notify("Alfred", "O Alfred continua ativo na bandeja.")
        else:
            self.root.iconify()

    def _handle_window_close(self) -> None:
        if self.preferences.minimize_to_tray and self.tray.available:
            self._hide_to_tray()
            return
        self._request_close(force=True)

    def _apply_preferences(
        self,
        preferences: DesktopPreferences,
        *,
        initial: bool = False,
    ) -> None:
        self.preferences = preferences
        self.voice_controls.set_enabled(preferences.voice_enabled and not self._closing)
        self.continuous_voice.config = ContinuousVoiceConfig(
            require_wake_word=True,
            active_window_seconds=30.0,
            speak_responses=preferences.speak_responses,
            barge_in_enabled=True,
        )
        if not preferences.voice_enabled and self._continuous_active:
            self._stop_continuous_voice()
        self.microphone_status.set(
            "Microfone: pronto" if preferences.voice_enabled else "Microfone: desativado"
        )
        self._schedule_status_refresh()
        if initial and preferences.start_minimized:
            self.root.after(250, self._hide_to_tray)

    def _backend_snapshot_failed(self, error: Exception) -> None:
        del error
        if self._closing:
            return
        self.api_status.set("API: indisponível")
        self.internet_status.set("Internet: desconhecido")

    def _apply_mode_status(self, data: dict[str, Any]) -> None:
        raw_internet = data.get("internet")
        if isinstance(raw_internet, dict):
            internet_state = str(raw_internet.get("state") or "desconhecido")
        else:
            internet_state = str(data.get("internet_state") or "desconhecido")

        effective_mode = str(data.get("effective_mode") or "").strip()
        if effective_mode:
            self.internet_status.set(
                f"Internet: {internet_state} • modo {effective_mode}"
            )
        else:
            self.internet_status.set(f"Internet: {internet_state}")

    def _api_event_callback(self, event: AlfredEvent) -> None:
        self._schedule_ui(lambda: self._handle_api_event(event))

    def _api_event_state_callback(
        self,
        state: EventConnectionState,
    ) -> None:
        self._schedule_ui(lambda: self._handle_api_event_state(state))

    def _api_event_error_callback(self, error: Exception) -> None:
        self._schedule_ui(lambda: self._handle_api_event_error(error))

    def _handle_api_event_state(
        self,
        state: EventConnectionState,
    ) -> None:
        if self._closing:
            return

        labels = {
            EventConnectionState.STOPPED: "API: desconectada",
            EventConnectionState.CONNECTING: "API: conectando...",
            EventConnectionState.CONNECTED: "API: conectada",
            EventConnectionState.RECONNECTING: "API: reconectando...",
            EventConnectionState.DISCONNECTED: "API: desconectada",
        }
        self.api_status.set(labels[state])

    def _handle_api_event_error(self, error: Exception) -> None:
        del error
        if self._closing:
            return
        if self.event_client.state != EventConnectionState.CONNECTED:
            self.api_status.set("API: reconectando...")

    def _handle_api_event(self, event: AlfredEvent) -> None:
        if self._closing:
            return

        event_type = event.event_type
        data = event.data

        if event_type in {"api.connected", "api.heartbeat", "api.pong"}:
            self.api_status.set("API: conectada")
            return

        if event_type in {"api.stopping", "api.stopped"}:
            self.api_status.set("API: desconectando...")
            return

        if event_type in {"mode.status", "mode.changed"}:
            self._apply_mode_status(data)
            return

        if event_type == "chat.started":
            if not self._continuous_active:
                self.activity_status.set("Atividade: Pensando...")
            self.history_page.handle_api_event(event_type)
            return

        if event_type == "chat.completed":
            route = str(data.get("provider_route") or "").strip()
            if route:
                self.model_status.set(f"Modelo: {route}")
            if not self._busy and not self._continuous_active:
                self.activity_status.set("Atividade: Pronto")
            self.history_page.handle_api_event(event_type)
            return

        if event_type == "chat.failed":
            self.activity_status.set("Atividade: Erro")
            self.history_page.handle_api_event(event_type)
            return

        if event_type.startswith("authorization.") or event_type == "process.authorization_required":
            self.permissions_page.handle_api_event(event_type, data)
            self.history_page.handle_api_event(event_type)
            if event_type in {"authorization.requested", "process.authorization_required"}:
                action = str(data.get("action") or data.get("process_name") or "ação sensível")
                if self.preferences.show_system_messages:
                    self.chat_view.append_system(f"Autorização necessária: {action}.")
                self.tray.notify("Alfred precisa de autorização", action)
            self.worker.submit(
                self.api_client.runtime_status,
                on_success=lambda result: self._apply_runtime_status(result) if isinstance(result, dict) else None,
                on_error=lambda _: None,
            )
            return

        if event_type.startswith("task."):
            self.tasks_page.handle_api_event(event_type, data)
            self.history_page.handle_api_event(event_type)
            if event_type in {"task.execution_finished", "task.approved", "task.denied"}:
                self.permissions_page.handle_api_event(event_type, data)
            if event_type in {"task.execution_finished", "task.completed"}:
                self.tray.notify("Tarefa do Alfred", "Uma tarefa foi atualizada ou concluída.")
            if not self._busy:
                self.activity_status.set("Atividade: Tarefa atualizada")
            return

        if event_type.startswith(("chat.", "memory.")):
            self.history_page.handle_api_event(event_type)

    def _schedule_ui(
        self,
        callback: Callable[[], None],
    ) -> None:
        if self._destroyed:
            return

        self._ui_callback_queue.put(
            callback
        )

    def _poll_worker(
        self,
    ) -> None:
        """Processa callbacks somente na thread principal do Tkinter."""

        if self._destroyed:
            return

        try:
            self.worker.drain_callbacks()
        except Exception as error:
            self._show_error(
                error
            )

        while not self._destroyed:
            try:
                callback = (
                    self._ui_callback_queue
                    .get_nowait()
                )
            except queue.Empty:
                break

            try:
                callback()
            except Exception as error:
                self._show_error(
                    error
                )
            finally:
                self._ui_callback_queue.task_done()

        if self._destroyed:
            return

        try:
            self.root.after(
                self.WORKER_POLL_INTERVAL_MS,
                self._poll_worker,
            )
        except tk.TclError:
            self._destroyed = True

    def _handle_enter(
        self,
        event: tk.Event[Any],
    ) -> str | None:
        if event.state & 0x0001:
            return None

        self._send_typed_message()
        return "break"

    def _send_typed_message(
        self,
    ) -> None:
        if (
            self._busy
            or self._closing
            or self._continuous_active
            or self._continuous_stopping
        ):
            return

        message = self.input_text.get(
            "1.0",
            tk.END,
        ).strip()

        if not message:
            return

        self.input_text.delete(
            "1.0",
            tk.END,
        )
        self.chat_view.append_user(
            message
        )
        self._set_busy(
            True,
            DesktopStatus.THINKING,
        )

        self.worker.submit(
            lambda: self.api_client.ask(
                message
            ),
            on_success=self._typed_response_ready,
            on_error=self._show_error,
        )

    def _typed_response_ready(
        self,
        result: object,
    ) -> None:
        if self._closing:
            return

        response = str(
            result
        ).strip()
        self.chat_view.append_assistant(
            response
        )

        if (
            response
            and self.voice_controls
            .speak_typed_responses.get()
        ):
            self.voice_controls.set_status(
                DesktopStatus.SPEAKING
            )
            self.worker.submit(
                lambda: self.voice.speak(
                    response
                ),
                on_success=(
                    lambda _: self._finish_activity()
                ),
                on_error=self._show_error,
            )
            return

        self._finish_activity()

    def _start_voice_turn(
        self,
    ) -> None:
        if not self.preferences.voice_enabled:
            self.microphone_status.set("Microfone: desativado")
            return
        if (
            self._busy
            or self._closing
            or self._continuous_active
            or self._continuous_stopping
        ):
            return

        self._set_busy(
            True,
            DesktopStatus.LISTENING,
        )
        self.microphone_status.set("Microfone: ouvindo")
        self.worker.submit(
            self._perform_voice_turn,
            on_success=self._voice_turn_finished,
            on_error=self._show_error,
        )

    def _perform_voice_turn(
        self,
    ) -> VoiceTurnResult:
        transcription = self.voice.listen_once()

        self._schedule_ui(
            lambda: self._voice_transcribed(
                transcription.text
            )
        )

        response = self.api_client.ask(
            transcription.text
        )

        self._schedule_ui(
            lambda: self._voice_response_ready(
                response
            )
        )

        self.voice.speak(
            response
        )
        return VoiceTurnResult(
            transcription=transcription,
            response=response,
        )

    def _voice_transcribed(
        self,
        text: str,
    ) -> None:
        if self._closing:
            return

        self.chat_view.append_user(
            text
        )
        self.voice_controls.set_status(
            DesktopStatus.THINKING
        )

    def _voice_response_ready(
        self,
        response: str,
    ) -> None:
        if self._closing:
            return

        self.chat_view.append_assistant(
            response
        )
        self.voice_controls.set_status(
            DesktopStatus.SPEAKING
        )

    def _voice_turn_finished(
        self,
        result: object,
    ) -> None:
        del result
        self._finish_activity()

    def _toggle_continuous_voice(
        self,
    ) -> None:
        if not self.preferences.voice_enabled or not self.preferences.continuous_voice_enabled:
            self.microphone_status.set("Microfone: conversa contínua desativada")
            return
        if self._closing:
            return

        if (
            self._continuous_active
            or self.continuous_voice.running
        ):
            self._stop_continuous_voice()
            return

        if self._busy or self._continuous_stopping:
            return

        self._continuous_active = True
        self._set_normal_interface_enabled(
            False
        )
        self.voice_controls.set_continuous_active(
            True
        )
        self.voice_controls.set_status(
            DesktopStatus.WAITING_WAKE_WORD
        )
        self.chat_view.append_system(
            'Conversa contínua iniciada. Diga "Alfred" '
            "seguido do pedido. Você pode falar durante "
            "a resposta para interrompê-la."
        )

        try:
            self.continuous_voice.start()
        except Exception as error:
            self._continuous_active = False
            self._set_normal_interface_enabled(
                True
            )
            self.voice_controls.set_continuous_active(
                False
            )
            self._show_error(
                error
            )

    def _stop_continuous_voice(
        self,
    ) -> None:
        if self._continuous_stopping:
            return

        self._continuous_active = False
        self._continuous_stopping = True
        self.voice_controls.set_continuous_active(
            False
        )
        self.voice_controls.set_continuous_stopping(
            True
        )
        self.voice_controls.set_status(
            DesktopStatus.CLOSING
        )

        self.continuous_voice.stop(
            wait=False
        )
        self._poll_continuous_stop()

    def _poll_continuous_stop(
        self,
    ) -> None:
        if self._closing:
            return

        if self.continuous_voice.running:
            self.root.after(
                150,
                self._poll_continuous_stop,
            )
            return

        self._continuous_stopping = False
        self.voice_controls.set_continuous_stopping(
            False
        )
        self.voice_controls.set_continuous_active(
            False
        )
        self._set_normal_interface_enabled(
            True
        )
        self.voice_controls.set_status(
            DesktopStatus.READY
        )
        self.chat_view.append_system(
            "Conversa contínua encerrada."
        )
        self.input_text.focus_set()

    def _continuous_state_callback(
        self,
        state: ContinuousVoiceState,
    ) -> None:
        self._schedule_ui(
            lambda: self._continuous_state_changed(
                state
            )
        )

    def _continuous_result_callback(
        self,
        result: VoiceTurnResult,
    ) -> None:
        self._schedule_ui(
            lambda: self._continuous_result_ready(
                result
            )
        )

    def _continuous_error_callback(
        self,
        error: Exception,
    ) -> None:
        self._schedule_ui(
            lambda: self._continuous_error(
                error
            )
        )

    def _continuous_state_changed(
        self,
        state: ContinuousVoiceState,
    ) -> None:
        if self._closing:
            return

        if state == ContinuousVoiceState.STOPPED:
            if (
                self._continuous_stopping
                and not self.continuous_voice.running
            ):
                self._poll_continuous_stop()
            return

        if not self._continuous_active:
            return

        mapping = {
            ContinuousVoiceState.WAITING_WAKE_WORD: (
                DesktopStatus.WAITING_WAKE_WORD
            ),
            ContinuousVoiceState.LISTENING: (
                DesktopStatus.LISTENING
            ),
            ContinuousVoiceState.THINKING: (
                DesktopStatus.THINKING
            ),
            ContinuousVoiceState.SPEAKING: (
                DesktopStatus.SPEAKING
            ),
            ContinuousVoiceState.INTERRUPTED: (
                DesktopStatus.INTERRUPTED
            ),
            ContinuousVoiceState.ERROR: (
                DesktopStatus.ERROR
            ),
        }
        status = mapping.get(
            state
        )

        if status is not None:
            self.voice_controls.set_status(
                status
            )
        microphone_labels = {
            ContinuousVoiceState.WAITING_WAKE_WORD: "Microfone: aguardando ‘Alfred’",
            ContinuousVoiceState.LISTENING: "Microfone: ouvindo",
            ContinuousVoiceState.THINKING: "Microfone: processando",
            ContinuousVoiceState.SPEAKING: "Microfone: fala ativa",
            ContinuousVoiceState.INTERRUPTED: "Microfone: interrompido",
            ContinuousVoiceState.ERROR: "Microfone: erro",
        }
        if state in microphone_labels:
            self.microphone_status.set(microphone_labels[state])

    def _continuous_result_ready(
        self,
        result: VoiceTurnResult,
    ) -> None:
        if (
            self._closing
            or not self._continuous_active
        ):
            return

        self.chat_view.append_user(
            result.transcription.text
        )
        self.chat_view.append_assistant(
            result.response
        )

    def _continuous_error(
        self,
        error: Exception,
    ) -> None:
        if self._closing:
            return

        self.chat_view.append_system(
            f"Erro na conversa contínua: {error}"
        )
        self.voice_controls.set_status(
            DesktopStatus.ERROR
        )
        self.root.bell()

    def _show_error(
        self,
        error: Exception,
    ) -> None:
        if self._closing:
            return

        self.chat_view.append_system(
            f"Erro: {error}"
        )
        self.voice_controls.set_status(
            DesktopStatus.ERROR
        )
        self.root.bell()
        self.root.after(
            1200,
            self._finish_activity,
        )

    def _finish_activity(
        self,
    ) -> None:
        if self._closing:
            return

        self._set_busy(
            False,
            DesktopStatus.READY,
        )
        self.microphone_status.set(
            "Microfone: pronto" if self.preferences.voice_enabled else "Microfone: desativado"
        )
        self.input_text.focus_set()

    def _set_busy(
        self,
        busy: bool,
        status: DesktopStatus,
    ) -> None:
        self._busy = busy

        if not self._continuous_active:
            self._set_normal_interface_enabled(
                not busy
            )

        self.voice_controls.set_busy(
            busy
        )
        self.voice_controls.set_status(
            status
        )
        if hasattr(self, "activity_status"):
            from desktop.models import STATUS_LABELS
            self.activity_status.set(f"Atividade: {STATUS_LABELS[status]}")

    def _set_normal_interface_enabled(
        self,
        enabled: bool,
    ) -> None:
        state = (
            tk.NORMAL
            if enabled
            else tk.DISABLED
        )
        self.send_button.configure(
            state=state
        )
        self.input_text.configure(
            state=state
        )
        self.clear_button.configure(
            state=state
        )

    def _clear_shortcut(
        self,
        event: tk.Event[Any],
    ) -> str:
        del event
        self._clear_conversation()
        return "break"

    def _clear_conversation(
        self,
    ) -> None:
        if (
            self._busy
            or self._closing
            or self._continuous_active
            or self._continuous_stopping
        ):
            return

        confirmed = messagebox.askyesno(
            "Limpar conversa",
            "Apagar todo o histórico permanente do Alfred?",
            parent=self.root,
        )

        if not confirmed:
            return

        try:
            # Todo o histórico de chat agora pertence ao backend da API.
            self.api_client.clear_memory_messages()
        except Exception as error:
            self._show_error(
                error
            )
            return

        self.chat_view.clear()
        self.chat_view.append_system(
            "Histórico apagado."
        )

    def _request_close(
        self,
        *,
        force: bool = False,
    ) -> None:
        del force
        if self._closing:
            return

        if self._busy:
            confirmed = messagebox.askyesno(
                "Encerrar Alfred",
                "Existe uma atividade em andamento. Encerrar "
                "assim que ela terminar?",
                parent=self.root,
            )

            if not confirmed:
                return

        self._closing = True
        self._set_closing_state()

        try:
            self.continuous_voice.stop(
                wait=False
            )
            self.voice.stop_speaking()
        except Exception:
            pass

        self.worker.submit(
            self._close_services,
            on_success=(
                lambda _: self._destroy_window()
            ),
            on_error=(
                lambda _: self._destroy_window()
            ),
        )

    def _set_closing_state(
        self,
    ) -> None:
        self.send_button.configure(
            state=tk.DISABLED
        )
        self.input_text.configure(
            state=tk.DISABLED
        )
        self.clear_button.configure(
            state=tk.DISABLED
        )
        self.voice_controls.set_enabled(
            False
        )
        self.voice_controls.set_status(
            DesktopStatus.CLOSING
        )
        if hasattr(self, "activity_status"):
            self.activity_status.set("Atividade: Encerrando...")

    def _close_services(
        self,
    ) -> None:
        try:
            self.tray.stop()
            self.event_client.stop(
                wait=True,
                timeout_seconds=4.0,
            )
            self.continuous_voice.stop(
                wait=True,
                timeout_seconds=25.0,
            )
            self.voice.close()
        finally:
            self.api_client.close()

    def _destroy_window(
        self,
    ) -> None:
        self._destroyed = True
        if self._status_refresh_job is not None:
            try:
                self.root.after_cancel(self._status_refresh_job)
            except tk.TclError:
                pass
            self._status_refresh_job = None
        self.worker.close(
            cancel_pending=True,
            discard_callbacks=True,
            wait=False,
        )

        try:
            self.root.destroy()
        except tk.TclError:
            pass
