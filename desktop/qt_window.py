from __future__ import annotations

from dataclasses import replace
from time import monotonic
from typing import Any

from desktop.api_client import AlfredAPIClient
from desktop.event_client import (
    AlfredEvent,
    AlfredEventClient,
    EventConnectionState,
)
from desktop.models import DesktopStatus
from desktop.preferences import (
    DesktopPreferences,
    DesktopPreferencesStore,
)
from desktop.qt_async import AsyncRunner
from desktop.qt_pages import (
    AuthorizationsPage,
    ChatPage,
    HistoryPage,
    PageStack,
    SettingsPage,
    TasksPage,
)
from desktop.qt_theme import build_stylesheet
from desktop.qt_widgets import (
    BackgroundWidget,
    GlassCard,
    StatusPanel,
    TitleBar,
)
from desktop.tray import TrayController
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QPalette, QResizeEvent
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizeGrip,
    QVBoxLayout,
)
from voice import (
    BargeInConfig,
    ContinuousVoiceConfig,
    ContinuousVoiceController,
    ContinuousVoiceState,
    ElevenLabsTTSConfig,
    TTSConfig,
    VoiceTurnResult,
    create_default_tts,
    create_default_voice_service,
)


class DesktopBridge(QObject):
    api_event = Signal(object)
    api_state = Signal(object)
    api_error = Signal(object)
    continuous_state = Signal(object)
    continuous_result = Signal(object)
    continuous_error = Signal(object)
    voice_transcribed = Signal(str)
    tray_open = Signal()
    tray_toggle_voice = Signal()
    tray_exit = Signal()


class AlfredDesktopWindow(QMainWindow):
    def __init__(self, settings: Any) -> None:
        super().__init__()
        self.settings = settings
        self.preferences_store = DesktopPreferencesStore()
        self.preferences = self.preferences_store.load()
        self.api_client = AlfredAPIClient()
        self.runner = AsyncRunner(self)
        self._voice_signature = self._voice_preferences_signature(
            self.preferences
        )
        self.voice = create_default_voice_service(
            tts_provider=self.preferences.tts_provider,
            tts_config=TTSConfig(
                voice=self.preferences.kokoro_voice,
            ),
            elevenlabs_config=self._elevenlabs_config(
                self.preferences
            ),
        )
        self.bridge = DesktopBridge(self)
        self._busy = False
        self._closing = False
        self._force_close = False
        self._continuous_active = False
        self._continuous_stopping = False
        self._last_error_message = ""
        self._last_error_at = 0.0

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
            on_state=self.bridge.continuous_state.emit,
            on_result=self.bridge.continuous_result.emit,
            on_error=self.bridge.continuous_error.emit,
        )
        self.event_client = AlfredEventClient(
            self.api_client,
            on_event=self.bridge.api_event.emit,
            on_state=self.bridge.api_state.emit,
            on_error=self.bridge.api_error.emit,
        )
        self.tray = TrayController(
            on_open=self.bridge.tray_open.emit,
            on_toggle_voice=self.bridge.tray_toggle_voice.emit,
            on_exit=self.bridge.tray_exit.emit,
        )

        self._configure_window()
        self._build_interface()
        self._connect_bridge()
        self._apply_preferences(self.preferences, initial=True)
        self.tray.start()
        self.event_client.start()

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._refresh_snapshot)
        self.status_timer.start(self.preferences.status_refresh_seconds * 1000)
        QTimer.singleShot(120, self._refresh_snapshot)
        QTimer.singleShot(350, self.authorizations_page.refresh)
        QTimer.singleShot(420, self.tasks_page.refresh)
        QTimer.singleShot(500, self.settings_page.refresh)
        if self.preferences.show_system_messages:
            self.chat_page.append_system(
                'Alfred está pronto. Diga "Alfred" para iniciar uma conversa por voz.'
            )

    def _configure_window(self) -> None:
        self.setWindowTitle(f"{self.settings.app_name} Desktop")
        self.resize(1280, 780)
        self.setMinimumSize(940, 620)
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground,
            True,
        )

    def _build_interface(self) -> None:
        self.background = BackgroundWidget(self.preferences)
        self.setCentralWidget(self.background)
        root = QVBoxLayout(self.background)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)
        self.title_bar = TitleBar()
        self.title_bar.minimize_requested.connect(self.showMinimized)
        self.title_bar.maximize_requested.connect(self._toggle_maximize)
        self.title_bar.close_requested.connect(self.close)
        root.addWidget(self.title_bar)

        body = QHBoxLayout()
        body.setSpacing(12)
        self.sidebar = self._build_sidebar()
        body.addWidget(self.sidebar)

        self.pages = PageStack()
        self.chat_page = ChatPage()
        self.authorizations_page = AuthorizationsPage(
            self.api_client,
            self.runner,
        )
        self.history_page = HistoryPage(
            self.api_client,
            self.runner,
        )
        self.tasks_page = TasksPage(
            self.api_client,
            self.runner,
        )
        self.settings_page = SettingsPage(
            self.api_client,
            self.runner,
            self.preferences,
        )
        for page in (
            self.chat_page,
            self.authorizations_page,
            self.history_page,
            self.tasks_page,
            self.settings_page,
        ):
            container = GlassCard()
            layout = QVBoxLayout(container)
            layout.setContentsMargins(22, 20, 22, 20)
            layout.addWidget(page)
            self.pages.addWidget(container)
        body.addWidget(self.pages, 1)
        self.status_panel = StatusPanel()
        body.addWidget(self.status_panel)
        root.addLayout(body, 1)
        resize_row = QHBoxLayout()
        resize_row.setContentsMargins(0, -4, -2, -2)
        resize_row.addStretch(1)
        resize_row.addWidget(QSizeGrip(self.background))
        root.addLayout(resize_row)

        self.chat_page.send_requested.connect(self._send_message)
        self.chat_page.voice_requested.connect(self._start_voice_turn)
        self.chat_page.continuous_requested.connect(self._toggle_continuous_voice)
        self.chat_page.clear_requested.connect(self._clear_conversation)
        self.authorizations_page.error_requested.connect(self._show_error)
        self.history_page.error_requested.connect(self._show_error)
        self.tasks_page.error_requested.connect(self._show_error)
        self.settings_page.error_requested.connect(self._show_error)
        self.settings_page.preferences_changed.connect(self._apply_preferences)
        self.setStyleSheet(build_stylesheet(self.preferences))

    def _build_sidebar(self) -> QFrame:
        sidebar = GlassCard(strong=True)
        sidebar.setFixedWidth(210)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 18, 14, 18)
        layout.setSpacing(7)
        greeting = QLabel("Bem-vindo, Senhor Wayne")
        greeting.setProperty("sectionTitle", True)
        greeting.setWordWrap(True)
        subtitle = QLabel("Como posso ajudar?")
        subtitle.setProperty("muted", True)
        layout.addWidget(greeting)
        layout.addWidget(subtitle)
        layout.addSpacing(18)
        self.navigation = QButtonGroup(self)
        self.navigation.setExclusive(True)
        self.nav_buttons: list[QPushButton] = []
        for index, (icon, text) in enumerate(
            (
                ("◈", "Conversa"),
                ("✓", "Autorizações"),
                ("◷", "Histórico"),
                ("◇", "Tarefas"),
                ("⚙", "Personalização"),
            )
        ):
            button = QPushButton(f"{icon}   {text}")
            button.setCheckable(True)
            button.setProperty("nav", True)
            button.clicked.connect(
                lambda checked=False, page=index: self._select_page(page)
            )
            self.navigation.addButton(button, index)
            self.nav_buttons.append(button)
            layout.addWidget(button)
        self.nav_buttons[0].setChecked(True)
        self.nav_buttons[0].setProperty("active", True)
        layout.addStretch(1)
        local = QLabel("●  LOCAL-FIRST")
        local.setProperty("accent", True)
        version = QLabel("Alfred Desktop · Qt")
        version.setProperty("muted", True)
        layout.addWidget(local)
        layout.addWidget(version)
        return sidebar

    def _connect_bridge(self) -> None:
        self.bridge.api_event.connect(self._handle_api_event)
        self.bridge.api_state.connect(self._handle_api_state)
        self.bridge.api_error.connect(self._handle_api_error)
        self.bridge.continuous_state.connect(self._continuous_state_changed)
        self.bridge.continuous_result.connect(self._continuous_result_ready)
        self.bridge.continuous_error.connect(self._continuous_error)
        self.bridge.voice_transcribed.connect(self._voice_transcribed)
        self.bridge.tray_open.connect(self._show_from_tray)
        self.bridge.tray_toggle_voice.connect(self._toggle_continuous_voice)
        self.bridge.tray_exit.connect(self._shutdown)

    def _select_page(self, index: int) -> None:
        self.pages.setCurrentIndex(index)
        for button_index, button in enumerate(self.nav_buttons):
            active = button_index == index
            button.setProperty("active", active)
            button.style().unpolish(button)
            button.style().polish(button)
        if index == 1:
            self.authorizations_page.refresh()
        elif index == 2:
            self.history_page.refresh()
        elif index == 3:
            self.tasks_page.refresh()
        elif index == 4:
            self.settings_page.refresh()

    def _toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def _show_from_tray(self) -> None:
        if self._closing:
            return
        self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "status_panel"):
            self.status_panel.setVisible(self.width() >= 1120)
        if hasattr(self, "sidebar"):
            self.sidebar.setFixedWidth(210 if self.width() >= 1040 else 178)

    def _send_message(self, message: str) -> None:
        if (
            self._busy
            or self._closing
            or self._continuous_active
            or self._continuous_stopping
        ):
            return
        self.chat_page.append_user(message)
        self._set_busy(True, DesktopStatus.THINKING)
        self.runner.submit(
            lambda: self.api_client.ask(message),
            on_success=self._typed_response_ready,
            on_error=self._show_error,
        )

    def _typed_response_ready(self, result: object) -> None:
        if self._closing:
            return
        response = str(result).strip()
        self.chat_page.append_assistant(response)
        if (
            response
            and self.preferences.voice_enabled
            and self.chat_page.speak_responses.isChecked()
        ):
            self._set_status(DesktopStatus.SPEAKING)
            self.runner.submit(
                lambda: self.voice.speak(response),
                on_success=lambda _: self._finish_activity(),
                on_error=self._show_error,
            )
            return
        self._finish_activity()

    def _start_voice_turn(self) -> None:
        if not self.preferences.voice_enabled:
            self._show_error(
                RuntimeError("O microfone está desativado nas configurações.")
            )
            return
        if (
            self._busy
            or self._closing
            or self._continuous_active
            or self._continuous_stopping
        ):
            return
        self._set_busy(True, DesktopStatus.LISTENING)
        self.status_panel.microphone.setText("Ouvindo")
        self.runner.submit(
            self._perform_voice_turn,
            on_success=self._voice_turn_finished,
            on_error=self._show_error,
        )

    def _perform_voice_turn(self) -> VoiceTurnResult:
        transcription = self.voice.listen_once()
        self.bridge.voice_transcribed.emit(transcription.text)
        response = self.api_client.ask(transcription.text)
        if response:
            self.voice.speak(response)
        return VoiceTurnResult(
            transcription=transcription,
            response=response,
        )

    def _voice_transcribed(self, text: str) -> None:
        if self._closing:
            return
        self.chat_page.append_user(text)
        self._set_status(DesktopStatus.THINKING)

    def _voice_turn_finished(self, result: object) -> None:
        if self._closing or not isinstance(result, VoiceTurnResult):
            return
        self.chat_page.append_assistant(result.response)
        self._finish_activity()

    def _toggle_continuous_voice(self) -> None:
        if (
            not self.preferences.voice_enabled
            or not self.preferences.continuous_voice_enabled
        ):
            self._show_error(
                RuntimeError("A conversa contínua está desativada nas configurações.")
            )
            return
        if self._closing:
            return
        if self._continuous_active or self.continuous_voice.running:
            self._stop_continuous_voice()
            return
        if self._busy or self._continuous_stopping:
            return
        self._continuous_active = True
        self.chat_page.set_continuous(True)
        self._set_status(DesktopStatus.WAITING_WAKE_WORD)
        self.status_panel.microphone.setText("Aguardando “Alfred”")
        if self.preferences.show_system_messages:
            self.chat_page.append_system(
                'Conversa contínua iniciada. Diga "Alfred" seguido do seu pedido.'
            )
        try:
            self.continuous_voice.start()
        except Exception as error:
            self._continuous_active = False
            self.chat_page.set_continuous(False)
            self._show_error(error)

    def _stop_continuous_voice(self) -> None:
        if self._continuous_stopping:
            return
        self._continuous_active = False
        self._continuous_stopping = True
        self.chat_page.set_continuous(False, stopping=True)
        self._set_status(DesktopStatus.CLOSING)
        self.continuous_voice.stop(wait=False)
        QTimer.singleShot(120, self._poll_continuous_stop)

    def _poll_continuous_stop(self) -> None:
        if self._closing:
            return
        if self.continuous_voice.running:
            QTimer.singleShot(120, self._poll_continuous_stop)
            return
        self._continuous_stopping = False
        self.chat_page.set_continuous(False)
        self._set_status(DesktopStatus.READY)
        self.status_panel.microphone.setText(
            "Pronto" if self.preferences.voice_enabled else "Desativado"
        )
        if self.preferences.show_system_messages:
            self.chat_page.append_system("Conversa contínua encerrada.")

    def _continuous_state_changed(self, state: object) -> None:
        if self._closing or not isinstance(state, ContinuousVoiceState):
            return
        mapping = {
            ContinuousVoiceState.WAITING_WAKE_WORD: DesktopStatus.WAITING_WAKE_WORD,
            ContinuousVoiceState.LISTENING: DesktopStatus.LISTENING,
            ContinuousVoiceState.THINKING: DesktopStatus.THINKING,
            ContinuousVoiceState.SPEAKING: DesktopStatus.SPEAKING,
            ContinuousVoiceState.INTERRUPTED: DesktopStatus.INTERRUPTED,
            ContinuousVoiceState.ERROR: DesktopStatus.ERROR,
        }
        status = mapping.get(state)
        if status is not None:
            self._set_status(status)
        labels = {
            ContinuousVoiceState.WAITING_WAKE_WORD: "Aguardando “Alfred”",
            ContinuousVoiceState.LISTENING: "Ouvindo",
            ContinuousVoiceState.THINKING: "Processando",
            ContinuousVoiceState.SPEAKING: "Fala ativa",
            ContinuousVoiceState.INTERRUPTED: "Ouvindo interrupção",
            ContinuousVoiceState.ERROR: "Erro",
        }
        if state in labels:
            self.status_panel.microphone.setText(labels[state])
        if state == ContinuousVoiceState.STOPPED and self._continuous_stopping:
            self._poll_continuous_stop()

    def _continuous_result_ready(self, result: object) -> None:
        if (
            self._closing
            or not self._continuous_active
            or not isinstance(result, VoiceTurnResult)
        ):
            return
        self.chat_page.append_user(result.transcription.text)
        self.chat_page.append_assistant(result.response)

    def _continuous_error(self, error: object) -> None:
        if self._closing:
            return
        self._show_error(
            error if isinstance(error, Exception) else RuntimeError(str(error))
        )

    def _clear_conversation(self) -> None:
        if (
            QMessageBox.question(
                self,
                "Limpar conversa",
                "Deseja apagar o histórico recente da conversa?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.runner.submit(
            self.api_client.clear_memory_messages,
            on_success=lambda _: self.chat_page.timeline.clear_messages(),
            on_error=self._show_error,
        )

    def _refresh_snapshot(self) -> None:
        if self._closing:
            return
        self.runner.submit(
            self._load_snapshot,
            on_success=self._snapshot_ready,
            on_error=self._snapshot_failed,
        )

    def _load_snapshot(self) -> dict[str, Any]:
        return {
            "health": self.api_client.health(),
            "providers": self.api_client.provider_status(force=False),
            "mode": self.api_client.mode_status(force_check=False),
            "runtime": self.api_client.runtime_status(),
        }

    def _snapshot_ready(self, result: object) -> None:
        if self._closing or not isinstance(result, dict):
            return
        self.title_bar.connection.setText("● API CONECTADA")
        health = result.get("health")
        if isinstance(health, dict):
            self.status_panel.model.setText(
                _safe_text(
                    health.get("model"),
                    self.settings.model_name,
                )
            )
        providers = result.get("providers")
        if isinstance(providers, dict):
            route = _safe_text(providers.get("last_route"))
            for line in route.splitlines():
                if line.casefold().startswith("selecionado:"):
                    self.status_panel.model.setText(line.split(":", 1)[1].strip())
                    break
        mode = result.get("mode")
        if isinstance(mode, dict):
            self._apply_mode(mode)
        runtime = result.get("runtime")
        if isinstance(runtime, dict):
            self._apply_runtime(runtime)

    def _snapshot_failed(self, error: Exception) -> None:
        del error
        if self._closing:
            return
        self.title_bar.connection.setText("● API INDISPONÍVEL")

    def _apply_mode(self, data: dict[str, Any]) -> None:
        internet = data.get("internet")
        state = (
            _safe_text(internet.get("state"), "desconhecido")
            if isinstance(internet, dict)
            else _safe_text(data.get("internet_state"), "desconhecido")
        )
        mode = _safe_text(data.get("effective_mode"), "auto")
        self.status_panel.mode.setText(f"{mode} · internet {state}")

    def _apply_runtime(self, data: dict[str, Any]) -> None:
        route = _safe_text(data.get("provider_route"))
        model = _safe_text(data.get("model"))
        if route or model:
            self.status_panel.model.setText(route or model)
        pending = int(data.get("pending_authorizations") or 0)
        self.status_panel.authorizations.setText(
            f"{pending} pendente" if pending == 1 else f"{pending} pendentes"
        )
        process = data.get("process") if isinstance(data.get("process"), dict) else {}
        cpu = float(process.get("cpu_percent") or 0.0)
        memory = int(process.get("memory_bytes") or 0) / (1024 * 1024)
        self.status_panel.resources.setText(f"CPU {cpu:.1f}% · RAM {memory:.0f} MB")
        mode = data.get("mode")
        if isinstance(mode, dict):
            self._apply_mode(mode)

    def _handle_api_state(self, state: object) -> None:
        labels = {
            EventConnectionState.STOPPED: "● API PARADA",
            EventConnectionState.CONNECTING: "● CONECTANDO",
            EventConnectionState.CONNECTED: "● API CONECTADA",
            EventConnectionState.RECONNECTING: "● RECONECTANDO",
            EventConnectionState.DISCONNECTED: "● API DESCONECTADA",
        }
        if isinstance(state, EventConnectionState):
            self.title_bar.connection.setText(labels[state])

    def _handle_api_error(self, error: object) -> None:
        del error
        if (
            not self._closing
            and self.event_client.state != EventConnectionState.CONNECTED
        ):
            self.title_bar.connection.setText("● RECONECTANDO")

    def _handle_api_event(self, event: object) -> None:
        if self._closing or not isinstance(event, AlfredEvent):
            return
        event_type = event.event_type
        data = event.data
        if event_type in {"api.connected", "api.heartbeat", "api.pong"}:
            self.title_bar.connection.setText("● API CONECTADA")
            return
        if event_type in {"mode.status", "mode.changed"}:
            self._apply_mode(data)
            return
        if event_type == "chat.started":
            if not self._continuous_active:
                self._set_status(DesktopStatus.THINKING)
            return
        if event_type == "chat.completed":
            route = _safe_text(data.get("provider_route"))
            if route:
                self.status_panel.model.setText(route)
            return
        if event_type == "chat.failed":
            self._set_status(DesktopStatus.ERROR)
            return
        if (
            event_type.startswith("authorization.")
            or event_type == "process.authorization_required"
        ):
            self.authorizations_page.refresh()
            self._refresh_snapshot()
            if (
                event_type
                in {
                    "authorization.requested",
                    "process.authorization_required",
                }
                and self.preferences.show_system_messages
            ):
                action = _safe_text(
                    data.get("action") or data.get("process_name"),
                    "ação sensível",
                )
                self.chat_page.append_system(f"Autorização necessária: {action}.")
                self.tray.notify(
                    "Alfred precisa de autorização",
                    action,
                )
            return
        if event_type.startswith("task."):
            self.tasks_page.refresh()
            if event_type in {"task.execution_finished", "task.completed"}:
                self.tray.notify(
                    "Tarefa do Alfred",
                    "Uma tarefa foi atualizada ou concluída.",
                )

    def _apply_preferences(
        self,
        preferences: object,
        *,
        initial: bool = False,
    ) -> None:
        if not isinstance(preferences, DesktopPreferences):
            return
        voice_signature = self._voice_preferences_signature(preferences)
        if (
            not initial
            and voice_signature != self._voice_signature
        ):
            self.voice.replace_tts(
                create_default_tts(
                    provider=preferences.tts_provider,
                    tts_config=TTSConfig(
                        voice=preferences.kokoro_voice,
                    ),
                    elevenlabs_config=self._elevenlabs_config(
                        preferences
                    ),
                )
            )
            self._voice_signature = voice_signature
        self.preferences = preferences
        effective_preferences = preferences
        if preferences.theme_mode == "system":
            color = QApplication.palette().color(QPalette.ColorRole.Window)
            effective_preferences = replace(
                preferences,
                theme_mode=("light" if color.lightness() >= 128 else "dark"),
            )
        self.background.set_preferences(effective_preferences)
        self.setStyleSheet(build_stylesheet(effective_preferences))
        self.status_panel.set_animations_enabled(preferences.animations_enabled)
        self.chat_page.speak_responses.setChecked(preferences.speak_responses)
        self.continuous_voice.config = ContinuousVoiceConfig(
            require_wake_word=True,
            active_window_seconds=30.0,
            speak_responses=preferences.speak_responses,
            barge_in_enabled=True,
        )
        if not preferences.voice_enabled and self._continuous_active:
            self._stop_continuous_voice()
        self.status_panel.microphone.setText(
            "Pronto" if preferences.voice_enabled else "Desativado"
        )
        if hasattr(self, "status_timer"):
            self.status_timer.setInterval(preferences.status_refresh_seconds * 1000)
        if not initial:
            self.settings_page.preferences = preferences

    def _elevenlabs_config(
        self,
        preferences: DesktopPreferences,
    ) -> ElevenLabsTTSConfig:
        return ElevenLabsTTSConfig(
            api_key=getattr(
                self.settings,
                "elevenlabs_api_key",
                None,
            ),
            voice_id=(
                preferences.elevenlabs_voice_id
                or getattr(
                    self.settings,
                    "elevenlabs_voice_id",
                    "",
                )
            ),
            model_id=getattr(
                self.settings,
                "elevenlabs_model_id",
                "eleven_multilingual_v2",
            ),
            base_url=getattr(
                self.settings,
                "elevenlabs_base_url",
                "https://api.elevenlabs.io",
            ),
            timeout_seconds=getattr(
                self.settings,
                "elevenlabs_timeout_seconds",
                60.0,
            ),
        )

    def _voice_preferences_signature(
        self,
        preferences: DesktopPreferences,
    ) -> tuple[str, str, str, str]:
        return (
            preferences.tts_provider,
            (
                preferences.elevenlabs_voice_id
                or getattr(
                    self.settings,
                    "elevenlabs_voice_id",
                    "",
                )
            ),
            preferences.kokoro_voice,
            getattr(
                self.settings,
                "elevenlabs_model_id",
                "eleven_multilingual_v2",
            ),
        )

    def _set_status(self, status: DesktopStatus) -> None:
        self.status_panel.set_status(status)

    def _set_busy(self, busy: bool, status: DesktopStatus) -> None:
        self._busy = busy
        self.chat_page.set_busy(busy)
        self._set_status(status)

    def _finish_activity(self) -> None:
        if self._closing:
            return
        self._set_busy(False, DesktopStatus.READY)
        self.status_panel.microphone.setText(
            "Pronto" if self.preferences.voice_enabled else "Desativado"
        )

    def _show_error(self, error: object) -> None:
        if self._closing:
            return
        message = str(error)
        now = monotonic()
        if (
            message == self._last_error_message
            and now - self._last_error_at < 12.0
        ):
            return
        self._last_error_message = message
        self._last_error_at = now
        self.chat_page.append_system(f"Não foi possível concluir: {message}")
        self._set_status(DesktopStatus.ERROR)
        QTimer.singleShot(1300, self._finish_activity)

    def closeEvent(self, event: QCloseEvent) -> None:
        if (
            not self._force_close
            and self.preferences.minimize_to_tray
            and self.tray.available
        ):
            event.ignore()
            self.hide()
            self.tray.notify(
                "Alfred",
                "O Alfred continua ativo na bandeja.",
            )
            return
        event.accept()
        self._close_services()

    def _shutdown(self) -> None:
        if self._closing:
            return
        self._force_close = True
        self.close()
        QApplication.quit()

    def _close_services(self) -> None:
        if self._closing:
            return
        self._closing = True
        if hasattr(self, "status_timer"):
            self.status_timer.stop()
        try:
            self.continuous_voice.stop(wait=False)
        except Exception:
            pass
        try:
            self.event_client.stop(wait=True)
        except Exception:
            pass
        try:
            self.tray.stop()
        except Exception:
            pass
        try:
            self.voice.close()
        except Exception:
            pass
        try:
            self.api_client.close()
        except Exception:
            pass
        self.runner.wait(2500)


def _safe_text(value: object, default: str = "") -> str:
    text = str(value or "").strip()
    return text or default
