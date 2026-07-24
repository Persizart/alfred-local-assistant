from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from desktop.models import ChatRole
from desktop.preferences import DesktopPreferences, DesktopPreferencesStore
from desktop.qt_async import AsyncRunner
from desktop.qt_widgets import ChatTimeline, GlassCard
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


def _items(payload: object, *keys: str) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, dict)]
    if not isinstance(payload, dict):
        return []
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, dict)]
    return []


def _text(value: object, default: str = "") -> str:
    result = str(value or "").strip()
    return result or default


class EnterTextEdit(QPlainTextEdit):
    send_requested = Signal()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if (
            event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter}
            and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            self.send_requested.emit()
            return
        super().keyPressEvent(event)


class PageHeader(QWidget):
    def __init__(
        self,
        title: str,
        subtitle: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(2)
        heading = QLabel(title)
        heading.setProperty("title", True)
        description = QLabel(subtitle)
        description.setProperty("muted", True)
        description.setWordWrap(True)
        layout.addWidget(heading)
        layout.addWidget(description)


class ChatPage(QWidget):
    send_requested = Signal(str)
    voice_requested = Signal()
    continuous_requested = Signal()
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        header_row = QHBoxLayout()
        header_row.addWidget(
            PageHeader(
                "Conversa",
                "Seu assistente local, atento e pronto para ajudar.",
            )
        )
        header_row.addStretch(1)
        self.clear_button = QPushButton("Limpar")
        self.clear_button.clicked.connect(self.clear_requested.emit)
        header_row.addWidget(self.clear_button)
        layout.addLayout(header_row)

        timeline_card = GlassCard()
        timeline_layout = QVBoxLayout(timeline_card)
        timeline_layout.setContentsMargins(8, 8, 8, 8)
        self.timeline = ChatTimeline()
        timeline_layout.addWidget(self.timeline)
        layout.addWidget(timeline_card, 1)

        composer = GlassCard(strong=True)
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(14, 12, 14, 12)
        composer_layout.setSpacing(10)
        self.input = EnterTextEdit()
        self.input.setPlaceholderText(
            "Converse com o Alfred...  Shift + Enter para nova linha"
        )
        self.input.setMaximumHeight(92)
        self.input.send_requested.connect(self._send)
        composer_layout.addWidget(self.input)
        actions = QHBoxLayout()
        self.voice_button = QPushButton("◉  Falar")
        self.voice_button.clicked.connect(self.voice_requested.emit)
        self.continuous_button = QPushButton("◌  Conversa contínua")
        self.continuous_button.clicked.connect(self.continuous_requested.emit)
        self.speak_responses = QCheckBox("Ler respostas")
        self.speak_responses.setChecked(True)
        self.send_button = QPushButton("Enviar")
        self.send_button.setProperty("primary", True)
        self.send_button.clicked.connect(self._send)
        actions.addWidget(self.voice_button)
        actions.addWidget(self.continuous_button)
        actions.addWidget(self.speak_responses)
        actions.addStretch(1)
        actions.addWidget(self.send_button)
        composer_layout.addLayout(actions)
        layout.addWidget(composer)

    def _send(self) -> None:
        message = self.input.toPlainText().strip()
        if not message:
            return
        self.input.clear()
        self.send_requested.emit(message)

    def append_user(self, content: str) -> None:
        self.timeline.append(ChatRole.USER, content)

    def append_assistant(self, content: str) -> None:
        self.timeline.append(ChatRole.ASSISTANT, content)

    def append_system(self, content: str) -> None:
        self.timeline.append(ChatRole.SYSTEM, content)

    def set_busy(self, busy: bool) -> None:
        self.input.setDisabled(busy)
        self.send_button.setDisabled(busy)
        self.voice_button.setDisabled(busy)
        self.input.setFocus()

    def set_continuous(self, active: bool, stopping: bool = False) -> None:
        if stopping:
            text = "Encerrando..."
        elif active:
            text = "■  Parar conversa"
        else:
            text = "◌  Conversa contínua"
        self.continuous_button.setText(text)
        self.input.setDisabled(active or stopping)
        self.send_button.setDisabled(active or stopping)
        self.voice_button.setDisabled(active or stopping)


class AuthorizationsPage(QWidget):
    error_requested = Signal(object)

    def __init__(
        self,
        api_client: Any,
        runner: AsyncRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.api_client = api_client
        self.runner = runner
        self._loading = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        row = QHBoxLayout()
        row.addWidget(
            PageHeader(
                "Autorizações",
                "Ações sensíveis aguardando sua confirmação.",
            )
        )
        row.addStretch(1)
        refresh = QPushButton("Atualizar")
        refresh.clicked.connect(self.refresh)
        row.addWidget(refresh)
        layout.addLayout(row)
        card = GlassCard()
        card_layout = QVBoxLayout(card)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Ação", "Motivo", "Risco", "Origem"])
        self.table.horizontalHeader().setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.ResizeToContents,
        )
        self.table.horizontalHeader().setSectionResizeMode(
            1,
            QHeaderView.ResizeMode.Stretch,
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        card_layout.addWidget(self.table)
        actions = QHBoxLayout()
        details = QPushButton("Detalhes")
        details.clicked.connect(self._details)
        deny = QPushButton("Negar")
        deny.setProperty("danger", True)
        deny.clicked.connect(self._deny)
        approve = QPushButton("Autorizar")
        approve.setProperty("primary", True)
        approve.clicked.connect(self._approve)
        actions.addStretch(1)
        actions.addWidget(details)
        actions.addWidget(deny)
        actions.addWidget(approve)
        card_layout.addLayout(actions)
        layout.addWidget(card, 1)

    def refresh(self) -> None:
        if self._loading:
            return
        self._loading = True
        self.runner.submit(
            self.api_client.list_authorizations,
            on_success=self._loaded,
            on_error=lambda _: None,
            on_finally=lambda: setattr(self, "_loading", False),
        )

    def _loaded(self, payload: object) -> None:
        records = _items(payload, "items", "authorizations")
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            action = QTableWidgetItem(_text(record.get("action"), "ação"))
            action.setData(
                Qt.ItemDataRole.UserRole,
                _text(record.get("authorization_id")),
            )
            action.setData(
                Qt.ItemDataRole.UserRole + 1,
                record,
            )
            self.table.setItem(row, 0, action)
            self.table.setItem(
                row,
                1,
                QTableWidgetItem(_text(record.get("reason"))),
            )
            self.table.setItem(
                row,
                2,
                QTableWidgetItem(_text(record.get("risk_level"), "alto")),
            )
            self.table.setItem(
                row,
                3,
                QTableWidgetItem(_text(record.get("agent"), "Alfred")),
            )

    def _selection(self) -> tuple[str, dict[str, Any]] | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if item is None:
            return None
        authorization_id = _text(item.data(Qt.ItemDataRole.UserRole))
        record = item.data(Qt.ItemDataRole.UserRole + 1)
        if not authorization_id or not isinstance(record, dict):
            return None
        return authorization_id, record

    def _details(self) -> None:
        selected = self._selection()
        if selected is None:
            return
        _, record = selected
        lines = [
            f"{key}: {value}"
            for key, value in record.items()
            if (value is not None and value != "" and value != [] and value != {})
        ]
        QMessageBox.information(
            self,
            "Detalhes da autorização",
            "\n".join(lines),
        )

    def _approve(self) -> None:
        selected = self._selection()
        if selected is None:
            return
        authorization_id, _ = selected
        self.runner.submit(
            lambda: self.api_client.approve_authorization(authorization_id),
            on_success=lambda _: self.refresh(),
            on_error=self.error_requested.emit,
        )

    def _deny(self) -> None:
        selected = self._selection()
        if selected is None:
            return
        authorization_id, _ = selected
        if (
            QMessageBox.question(
                self,
                "Negar autorização",
                "Deseja negar esta ação?",
            )
            != QMessageBox.StandardButton.Yes
        ):
            return
        self.runner.submit(
            lambda: self.api_client.deny_authorization(authorization_id),
            on_success=lambda _: self.refresh(),
            on_error=self.error_requested.emit,
        )


class HistoryPage(QWidget):
    error_requested = Signal(object)

    def __init__(
        self,
        api_client: Any,
        runner: AsyncRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.api_client = api_client
        self.runner = runner
        self.records: list[dict[str, Any]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        header = QHBoxLayout()
        header.addWidget(
            PageHeader(
                "Histórico",
                "Conversas, memórias, tarefas e auditoria em um só lugar.",
            )
        )
        header.addStretch(1)
        self.category = QComboBox()
        self.category.addItems(
            ["Tudo", "Conversas", "Memórias", "Tarefas", "Auditoria"]
        )
        self.category.currentIndexChanged.connect(self.refresh)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Pesquisar")
        self.search.textChanged.connect(self._render)
        refresh = QPushButton("Atualizar")
        refresh.clicked.connect(self.refresh)
        header.addWidget(self.category)
        header.addWidget(self.search)
        header.addWidget(refresh)
        layout.addLayout(header)
        card = GlassCard()
        card_layout = QVBoxLayout(card)
        self.list = QListWidget()
        self.list.setSpacing(7)
        card_layout.addWidget(self.list)
        layout.addWidget(card, 1)

    def refresh(self) -> None:
        categories = ("all", "conversation", "memory", "tasks", "audit")
        category = categories[self.category.currentIndex()]
        self.runner.submit(
            lambda: self.api_client.history(
                category=category,
                limit=300,
            ),
            on_success=self._loaded,
            on_error=lambda _: None,
        )

    def _loaded(self, payload: object) -> None:
        self.records = _items(payload, "items", "history")
        self._render()

    def _render(self) -> None:
        query = self.search.text().strip().casefold()
        self.list.clear()
        for record in self.records:
            title = _text(
                record.get("title") or record.get("role") or record.get("category"),
                "Registro",
            )
            content = _text(
                record.get("content")
                or record.get("message")
                or record.get("description")
            )
            timestamp = _text(record.get("created_at") or record.get("timestamp"))
            text = f"{title}\n{content}"
            if timestamp:
                text += f"\n{timestamp}"
            if query and query not in text.casefold():
                continue
            self.list.addItem(text)


class TasksPage(QWidget):
    error_requested = Signal(object)

    def __init__(
        self,
        api_client: Any,
        runner: AsyncRunner,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.api_client = api_client
        self.runner = runner
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)
        header = QHBoxLayout()
        header.addWidget(
            PageHeader(
                "Tarefas",
                "Planejamento e execução pelo CoreRuntime do Alfred.",
            )
        )
        header.addStretch(1)
        refresh = QPushButton("Atualizar")
        refresh.clicked.connect(self.refresh)
        header.addWidget(refresh)
        layout.addLayout(header)
        creator = GlassCard(strong=True)
        creator_layout = QHBoxLayout(creator)
        self.request = QLineEdit()
        self.request.setPlaceholderText("Descreva uma tarefa para o Alfred planejar")
        create = QPushButton("Criar tarefa")
        create.setProperty("primary", True)
        create.clicked.connect(self._create)
        creator_layout.addWidget(self.request, 1)
        creator_layout.addWidget(create)
        layout.addWidget(creator)
        card = GlassCard()
        card_layout = QVBoxLayout(card)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            ["Tarefa", "Estado", "Etapa", "Atualização"]
        )
        self.table.horizontalHeader().setSectionResizeMode(
            0,
            QHeaderView.ResizeMode.Stretch,
        )
        for column in (1, 2, 3):
            self.table.horizontalHeader().setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents,
            )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        card_layout.addWidget(self.table)
        actions = QHBoxLayout()
        for text, slot, primary, danger in (
            ("Detalhes", self._details, False, False),
            ("Executar", self._execute, True, False),
            ("Autorizar", self._approve, False, False),
            ("Negar", self._deny, False, True),
            ("Pausar", self._pause, False, False),
            ("Retomar", self._resume, False, False),
            ("Cancelar", self._cancel, False, True),
            ("Recuperar", self._recover, False, False),
        ):
            button = QPushButton(text)
            button.setProperty("primary", primary)
            button.setProperty("danger", danger)
            button.clicked.connect(slot)
            actions.addWidget(button)
        card_layout.addLayout(actions)
        layout.addWidget(card, 1)

    def refresh(self) -> None:
        self.runner.submit(
            lambda: self.api_client.list_tasks(limit=200),
            on_success=self._loaded,
            on_error=lambda _: None,
        )

    def _loaded(self, payload: object) -> None:
        records = _items(payload, "items", "tasks")
        self.table.setRowCount(len(records))
        for row, record in enumerate(records):
            title = QTableWidgetItem(
                _text(
                    record.get("user_request")
                    or record.get("title")
                    or record.get("description"),
                    "Tarefa",
                )
            )
            title.setData(
                Qt.ItemDataRole.UserRole,
                _text(record.get("task_id") or record.get("id")),
            )
            title.setData(
                Qt.ItemDataRole.UserRole + 1,
                record,
            )
            self.table.setItem(row, 0, title)
            self.table.setItem(
                row,
                1,
                QTableWidgetItem(_text(record.get("status"), "desconhecido")),
            )
            self.table.setItem(
                row,
                2,
                QTableWidgetItem(
                    _text(record.get("current_step") or record.get("step_index"))
                ),
            )
            self.table.setItem(
                row,
                3,
                QTableWidgetItem(
                    _text(record.get("updated_at") or record.get("created_at"))
                ),
            )

    def _selection(self) -> tuple[str, dict[str, Any]] | None:
        row = self.table.currentRow()
        if row < 0:
            return None
        item = self.table.item(row, 0)
        if item is None:
            return None
        task_id = _text(item.data(Qt.ItemDataRole.UserRole))
        record = item.data(Qt.ItemDataRole.UserRole + 1)
        if not task_id or not isinstance(record, dict):
            return None
        return task_id, record

    def _create(self) -> None:
        request = self.request.text().strip()
        if not request:
            return
        self.request.clear()
        self.runner.submit(
            lambda: self.api_client.create_task(request),
            on_success=lambda _: self.refresh(),
            on_error=self.error_requested.emit,
        )

    def _details(self) -> None:
        selected = self._selection()
        if selected is None:
            return
        task_id, _ = selected
        self.runner.submit(
            lambda: self.api_client.get_task(task_id),
            on_success=lambda result: QMessageBox.information(
                self,
                "Detalhes da tarefa",
                "\n".join(
                    f"{key}: {value}"
                    for key, value in (
                        result.items()
                        if isinstance(result, dict)
                        else [("resultado", result)]
                    )
                ),
            ),
            on_error=self.error_requested.emit,
        )

    def _action(self, function: Any) -> None:
        selected = self._selection()
        if selected is None:
            return
        task_id, _ = selected
        self.runner.submit(
            lambda: function(task_id),
            on_success=lambda _: self.refresh(),
            on_error=self.error_requested.emit,
        )

    def _execute(self) -> None:
        self._action(self.api_client.execute_task)

    def _approve(self) -> None:
        self._action(self.api_client.approve_task)

    def _deny(self) -> None:
        self._action(
            lambda task_id: self.api_client.deny_task(
                task_id,
                reason="Negada pelo usuário no Alfred Desktop.",
            )
        )

    def _pause(self) -> None:
        self._action(self.api_client.pause_task)

    def _resume(self) -> None:
        self._action(self.api_client.resume_task)

    def _cancel(self) -> None:
        self._action(
            lambda task_id: self.api_client.cancel_task(
                task_id,
                reason="Cancelada pelo usuário no Alfred Desktop.",
            )
        )

    def _recover(self) -> None:
        self._action(self.api_client.recover_task)


class SettingsPage(QWidget):
    preferences_changed = Signal(object)
    error_requested = Signal(object)

    def __init__(
        self,
        api_client: Any,
        runner: AsyncRunner,
        preferences: DesktopPreferences,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.api_client = api_client
        self.runner = runner
        self.preferences = preferences
        self.store = DesktopPreferencesStore()
        self._provider_order: list[str] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)
        root.addWidget(
            PageHeader(
                "Personalização",
                "Aparência, fundo, transparência, operação e voz.",
            )
        )
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 8, 8)
        layout.setSpacing(14)
        scroll.setWidget(content)
        root.addWidget(scroll, 1)

        appearance = GlassCard()
        appearance_layout = QVBoxLayout(appearance)
        title = QLabel("Tema e fundo")
        title.setProperty("sectionTitle", True)
        appearance_layout.addWidget(title)
        theme_row = QHBoxLayout()
        self.theme = QComboBox()
        self.theme.addItem("Escuro", "dark")
        self.theme.addItem("Claro", "light")
        self.theme.addItem("Seguir sistema", "system")
        index = self.theme.findData(preferences.theme_mode)
        self.theme.setCurrentIndex(max(0, index))
        self.accent = QPushButton(preferences.accent_color)
        self.accent.clicked.connect(self._choose_accent)
        choose_background = QPushButton("Escolher imagem")
        choose_background.clicked.connect(self._choose_background)
        clear_background = QPushButton("Usar fundo padrão")
        clear_background.clicked.connect(self._clear_background)
        theme_row.addWidget(QLabel("Tema"))
        theme_row.addWidget(self.theme)
        theme_row.addWidget(QLabel("Cor principal"))
        theme_row.addWidget(self.accent)
        theme_row.addStretch(1)
        theme_row.addWidget(choose_background)
        theme_row.addWidget(clear_background)
        appearance_layout.addLayout(theme_row)
        self.background_path = QLabel(
            preferences.background_image or "Fundo original do Alfred"
        )
        self.background_path.setProperty("muted", True)
        self.background_path.setWordWrap(True)
        appearance_layout.addWidget(self.background_path)
        self.brightness = self._slider(
            appearance_layout,
            "Brilho do fundo",
            10,
            100,
            preferences.background_brightness,
        )
        self.blur = self._slider(
            appearance_layout,
            "Desfoque do fundo",
            0,
            40,
            preferences.background_blur,
        )
        self.opacity = self._slider(
            appearance_layout,
            "Transparência dos painéis",
            8,
            85,
            preferences.panel_opacity,
        )
        self.animations = QCheckBox("Ativar animações da interface")
        self.animations.setChecked(preferences.animations_enabled)
        appearance_layout.addWidget(self.animations)
        layout.addWidget(appearance)

        operation = GlassCard()
        operation_layout = QFormLayout(operation)
        operation_title = QLabel("Backend e operação")
        operation_title.setProperty("sectionTitle", True)
        operation_layout.addRow(operation_title)
        self.mode = QComboBox()
        self.mode.addItems(["auto", "offline", "online"])
        operation_layout.addRow("Modo de operação", self.mode)
        provider_row = QWidget()
        provider_layout = QHBoxLayout(provider_row)
        provider_layout.setContentsMargins(0, 0, 0, 0)
        self.providers = QListWidget()
        self.providers.setMaximumHeight(110)
        up = QPushButton("▲")
        down = QPushButton("▼")
        up.clicked.connect(lambda: self._move_provider(-1))
        down.clicked.connect(lambda: self._move_provider(1))
        buttons = QVBoxLayout()
        buttons.addWidget(up)
        buttons.addWidget(down)
        provider_layout.addWidget(self.providers, 1)
        provider_layout.addLayout(buttons)
        operation_layout.addRow("Ordem dos provedores", provider_row)
        layout.addWidget(operation)

        voice = GlassCard()
        voice_layout = QVBoxLayout(voice)
        voice_title = QLabel("Desktop e voz")
        voice_title.setProperty("sectionTitle", True)
        voice_layout.addWidget(voice_title)
        self.checks: dict[str, QCheckBox] = {}
        labels = {
            "start_minimized": "Iniciar minimizado",
            "minimize_to_tray": "Minimizar para a bandeja ao fechar",
            "show_system_messages": "Exibir mensagens do sistema",
            "voice_enabled": "Ativar microfone e voz",
            "continuous_voice_enabled": "Permitir conversa contínua",
            "require_wake_word": "Exigir a palavra Alfred",
            "speak_responses": "Falar respostas",
        }
        for key, label in labels.items():
            check = QCheckBox(label)
            check.setChecked(bool(getattr(preferences, key)))
            self.checks[key] = check
            voice_layout.addWidget(check)
        tts_form = QFormLayout()
        self.tts_provider = QComboBox()
        self.tts_provider.addItem(
            "ElevenLabs com Kokoro de reserva",
            "elevenlabs",
        )
        self.tts_provider.addItem("Somente Kokoro", "kokoro")
        index = self.tts_provider.findData(preferences.tts_provider)
        self.tts_provider.setCurrentIndex(max(0, index))
        tts_form.addRow("Voz principal", self.tts_provider)
        self.elevenlabs_voice_id = QLineEdit(
            preferences.elevenlabs_voice_id
        )
        self.elevenlabs_voice_id.setPlaceholderText(
            "Voice ID da ElevenLabs"
        )
        tts_form.addRow(
            "Voice ID da ElevenLabs",
            self.elevenlabs_voice_id,
        )
        self.kokoro_voice = QComboBox()
        self.kokoro_voice.addItem("Alex", "pm_alex")
        self.kokoro_voice.addItem("Santa", "pm_santa")
        self.kokoro_voice.addItem("Dora", "pf_dora")
        index = self.kokoro_voice.findData(preferences.kokoro_voice)
        self.kokoro_voice.setCurrentIndex(max(0, index))
        tts_form.addRow("Voz Kokoro de reserva", self.kokoro_voice)
        voice_layout.addLayout(tts_form)
        key_notice = QLabel(
            "A chave é lida de ELEVENLABS_API_KEY e não é salva pelo Desktop."
        )
        key_notice.setProperty("muted", True)
        key_notice.setWordWrap(True)
        voice_layout.addWidget(key_notice)
        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("Atualizar indicadores a cada"))
        self.interval = QSpinBox()
        self.interval.setRange(2, 60)
        self.interval.setValue(preferences.status_refresh_seconds)
        interval_row.addWidget(self.interval)
        interval_row.addWidget(QLabel("segundos"))
        interval_row.addStretch(1)
        voice_layout.addLayout(interval_row)
        layout.addWidget(voice)
        actions = QHBoxLayout()
        actions.addStretch(1)
        reset = QPushButton("Restaurar visual")
        reset.clicked.connect(self._reset_visual)
        save = QPushButton("Aplicar configurações")
        save.setProperty("primary", True)
        save.clicked.connect(self._save)
        actions.addWidget(reset)
        actions.addWidget(save)
        layout.addLayout(actions)
        self.save_status = QLabel("")
        self.save_status.setProperty("muted", True)
        layout.addWidget(self.save_status)
        self.theme.currentIndexChanged.connect(self._preview)
        self.brightness.valueChanged.connect(self._preview)
        self.blur.valueChanged.connect(self._preview)
        self.opacity.valueChanged.connect(self._preview)
        self.animations.toggled.connect(self._preview)

    @staticmethod
    def _slider(
        layout: QVBoxLayout,
        label: str,
        minimum: int,
        maximum: int,
        value: int,
    ) -> QSlider:
        row = QHBoxLayout()
        name = QLabel(label)
        display = QLabel(str(value))
        display.setMinimumWidth(32)
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(minimum, maximum)
        slider.setValue(value)
        slider.valueChanged.connect(lambda current: display.setText(str(current)))
        row.addWidget(name)
        row.addWidget(slider, 1)
        row.addWidget(display)
        layout.addLayout(row)
        return slider

    def refresh(self) -> None:
        self.runner.submit(
            self.api_client.runtime_settings,
            on_success=self._loaded,
            on_error=self._refresh_failed,
        )

    def _refresh_failed(self, error: object) -> None:
        del error
        self.save_status.setText(
            "API desconectada. A personalização visual continua disponível."
        )

    def _loaded(self, payload: object) -> None:
        if not isinstance(payload, dict):
            return
        mode = _text(payload.get("mode_preference"), "auto")
        index = self.mode.findText(mode)
        self.mode.setCurrentIndex(max(0, index))
        raw_order = payload.get("provider_order")
        self._provider_order = (
            [str(item) for item in raw_order] if isinstance(raw_order, list) else []
        )
        self._render_providers()

    def _render_providers(self) -> None:
        self.providers.clear()
        self.providers.addItems(self._provider_order)

    def _move_provider(self, delta: int) -> None:
        row = self.providers.currentRow()
        target = row + delta
        if row < 0 or target < 0 or target >= len(self._provider_order):
            return
        self._provider_order[row], self._provider_order[target] = (
            self._provider_order[target],
            self._provider_order[row],
        )
        self._render_providers()
        self.providers.setCurrentRow(target)

    def _choose_accent(self) -> None:
        color = QColorDialog.getColor(
            QColor(self.accent.text()),
            self,
            "Cor principal do Alfred",
        )
        if color.isValid():
            self.accent.setText(color.name().upper())
            self._preview()

    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Escolher fundo",
            str(Path.home()),
            "Imagens (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if path:
            self.background_path.setText(path)
            self._preview()

    def _clear_background(self) -> None:
        self.background_path.setText("Fundo original do Alfred")
        self._preview()

    def _reset_visual(self) -> None:
        defaults = DesktopPreferences()
        index = self.theme.findData(defaults.theme_mode)
        self.theme.setCurrentIndex(max(0, index))
        self.accent.setText(defaults.accent_color)
        self.background_path.setText("Fundo original do Alfred")
        self.brightness.setValue(defaults.background_brightness)
        self.blur.setValue(defaults.background_blur)
        self.opacity.setValue(defaults.panel_opacity)
        self.animations.setChecked(defaults.animations_enabled)
        self._preview()

    def _collect(self) -> DesktopPreferences:
        background = self.background_path.text().strip()
        if background == "Fundo original do Alfred":
            background = ""
        values = {key: check.isChecked() for key, check in self.checks.items()}
        return replace(
            self.preferences,
            **values,
            status_refresh_seconds=self.interval.value(),
            theme_mode=_text(self.theme.currentData(), "dark"),
            accent_color=self.accent.text().strip().upper(),
            background_image=background,
            background_brightness=self.brightness.value(),
            panel_opacity=self.opacity.value(),
            background_blur=self.blur.value(),
            animations_enabled=self.animations.isChecked(),
            tts_provider=_text(
                self.tts_provider.currentData(),
                "elevenlabs",
            ),
            elevenlabs_voice_id=self.elevenlabs_voice_id.text().strip(),
            kokoro_voice=_text(
                self.kokoro_voice.currentData(),
                "pm_alex",
            ),
        )

    def _save(self) -> None:
        preferences = self._collect()
        mode = self.mode.currentText().strip().casefold()
        providers = list(self._provider_order)
        try:
            self.store.save(preferences)
        except Exception as error:
            self.error_requested.emit(error)
            return
        self.preferences = preferences
        self.preferences_changed.emit(preferences)
        self.save_status.setText("Aparência salva. Sincronizando com a API...")
        self.runner.submit(
            lambda: self.api_client.update_runtime_settings(
                mode_preference=mode,
                provider_order=providers,
            ),
            on_success=self._runtime_saved,
            on_error=self._runtime_save_failed,
        )

    def _preview(self, *_: object) -> None:
        if not hasattr(self, "save_status"):
            return
        self.preferences_changed.emit(self._collect())
        self.save_status.setText("Pré-visualização ativa. Clique em Aplicar para salvar.")

    def _runtime_saved(self, result: object) -> None:
        del result
        self.save_status.setText("Aparência e configurações da API salvas.")

    def _runtime_save_failed(self, error: object) -> None:
        del error
        self.save_status.setText(
            "Aparência salva. A API está desconectada; o visual já foi aplicado."
        )


class EmptyPage(QWidget):
    def __init__(
        self,
        title: str,
        subtitle: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addWidget(PageHeader(title, subtitle))
        layout.addStretch(1)


class PageStack(QStackedWidget):
    pass
