from __future__ import annotations

from pathlib import Path

from desktop.models import STATUS_LABELS, ChatRole, DesktopStatus
from desktop.preferences import DesktopPreferences
from desktop.qt_theme import theme_palette
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from PySide6.QtCore import (
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QImage,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPixmap,
    QRadialGradient,
    QResizeEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


class GlassCard(QFrame):
    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        strong: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setProperty("strongCard" if strong else "glassCard", True)


class BackgroundWidget(QWidget):
    def __init__(
        self,
        preferences: DesktopPreferences,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.preferences = preferences
        self._background: QPixmap | None = None
        self._background_path = ""
        self._reload_timer = QTimer(self)
        self._reload_timer.setSingleShot(True)
        self._reload_timer.timeout.connect(self._reload_background)
        self._reload_background()

    def set_preferences(self, preferences: DesktopPreferences) -> None:
        self.preferences = preferences
        self._reload_timer.start(30)
        self.update()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._reload_timer.start(90)

    def _reload_background(self) -> None:
        configured = self.preferences.background_image.strip()
        path = (
            Path(configured).expanduser()
            if configured
            else Path(__file__).resolve().parent / "assets" / "alfred_nebula.png"
        )
        if not path.is_file() or self.width() < 2 or self.height() < 2:
            self._background = None
            self._background_path = ""
            self.update()
            return
        try:
            with Image.open(path) as source:
                image = ImageOps.fit(
                    source.convert("RGB"),
                    (self.width(), self.height()),
                    method=Image.Resampling.LANCZOS,
                )
                blur = self.preferences.background_blur
                if blur:
                    image = image.filter(ImageFilter.GaussianBlur(radius=blur))
                image = ImageEnhance.Brightness(image).enhance(
                    self.preferences.background_brightness / 100
                )
                data = image.tobytes("raw", "RGB")
                qt_image = QImage(
                    data,
                    image.width,
                    image.height,
                    image.width * 3,
                    QImage.Format.Format_RGB888,
                ).copy()
                self._background = QPixmap.fromImage(qt_image)
                self._background_path = str(path)
        except Exception:
            self._background = None
            self._background_path = ""
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._background is not None:
            painter.drawPixmap(self.rect(), self._background)
        else:
            palette = theme_palette(self.preferences)
            gradient = QLinearGradient(0, 0, self.width(), self.height())
            if palette.mode == "light":
                gradient.setColorAt(0.0, QColor("#E8EEFF"))
                gradient.setColorAt(0.48, QColor("#F4E9FF"))
                gradient.setColorAt(1.0, QColor("#E5F7F2"))
            else:
                gradient.setColorAt(0.0, QColor("#061323"))
                gradient.setColorAt(0.48, QColor("#0B3159"))
                gradient.setColorAt(1.0, QColor("#10233C"))
            painter.fillRect(self.rect(), gradient)
            for center, color, radius in (
                (
                    QPointF(self.width() * 0.72, self.height() * 0.20),
                    QColor(53, 142, 255, 92),
                    self.width() * 0.62,
                ),
                (
                    QPointF(self.width() * 0.38, self.height() * 0.82),
                    QColor(26, 203, 225, 46),
                    self.width() * 0.52,
                ),
                (
                    QPointF(self.width() * 0.96, self.height() * 0.90),
                    QColor(120, 72, 255, 52),
                    self.width() * 0.44,
                ),
            ):
                glow = QRadialGradient(center, radius)
                glow.setColorAt(0.0, color)
                glow.setColorAt(
                    1.0,
                    QColor(color.red(), color.green(), color.blue(), 0),
                )
                painter.fillRect(self.rect(), glow)


class BlackHoleIcon(QWidget):
    def __init__(
        self,
        size: int = 38,
        parent: QWidget | None = None,
        *,
        animated: bool = False,
    ) -> None:
        super().__init__(parent)
        self._phase = 0
        self._pixmap = QPixmap(
            str(Path(__file__).resolve().parent / "assets" / "black_hole.png")
        )
        self.setFixedSize(size, size)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._animate)
        if animated:
            self.timer.start(55)

    def set_animated(self, enabled: bool) -> None:
        if enabled:
            self.timer.start(55)
        else:
            self.timer.stop()
        self.update()

    def _animate(self) -> None:
        self._phase = (self._phase + 1) % 80
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        if self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        side = min(self.width(), self.height())
        pulse = (40 - abs(40 - self._phase)) / 40
        rendered_side = side * (0.96 + pulse * 0.04)
        target = QRectF(
            (self.width() - rendered_side) / 2,
            (self.height() - rendered_side) / 2,
            rendered_side,
            rendered_side,
        )
        painter.setOpacity(0.92 + pulse * 0.08)
        painter.drawPixmap(
            target,
            self._pixmap,
            QRectF(self._pixmap.rect()),
        )


class TitleBar(QWidget):
    minimize_requested = Signal()
    maximize_requested = Signal()
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(52)
        self._drag_position: QPoint | None = None
        layout = QHBoxLayout(self)
        layout.setContentsMargins(18, 7, 8, 7)
        layout.setSpacing(8)

        mark = BlackHoleIcon(38)
        name = QLabel("ALFRED")
        name.setStyleSheet("font-size: 12pt; font-weight: 750; letter-spacing: 2px;")
        self.subtitle = QLabel("ASSISTENTE PESSOAL")
        self.subtitle.setProperty("muted", True)
        self.subtitle.setStyleSheet("font-size: 8pt; letter-spacing: 1px;")

        brand = QVBoxLayout()
        brand.setSpacing(0)
        brand.addWidget(name)
        brand.addWidget(self.subtitle)
        layout.addWidget(mark)
        layout.addLayout(brand)
        layout.addStretch(1)

        self.connection = QLabel("● API")
        self.connection.setProperty("accent", True)
        layout.addWidget(self.connection)

        for text, tooltip, signal in (
            ("—", "Minimizar", self.minimize_requested),
            ("□", "Maximizar", self.maximize_requested),
            ("×", "Fechar", self.close_requested),
        ):
            button = QPushButton(text)
            button.setToolTip(tooltip)
            button.setFixedSize(40, 34)
            button.setStyleSheet(
                "QPushButton { border: none; background: transparent; "
                "font-size: 13pt; padding: 0; }"
                "QPushButton:hover { color: #79A7FF; }"
            )
            if text == "×":
                button.setProperty("danger", True)
            button.clicked.connect(signal.emit)
            layout.addWidget(button)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_position = event.globalPosition().toPoint()
            window = self.window().windowHandle()
            if window is not None and hasattr(window, "startSystemMove"):
                window.startSystemMove()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.maximize_requested.emit()
        super().mouseDoubleClickEvent(event)


class StatusOrb(BlackHoleIcon):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(154, parent, animated=True)
        self._status = DesktopStatus.READY

    def set_status(self, status: DesktopStatus) -> None:
        self._status = status
        self.update()


class MessageBubble(QFrame):
    def __init__(
        self,
        role: ChatRole,
        content: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.role = role
        self.setProperty("messageRole", role.value)
        self.setMaximumWidth(760)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Minimum,
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.setSpacing(2)
        text = QLabel(content)
        text.setWordWrap(True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        text.setOpenExternalLinks(True)
        if role == ChatRole.SYSTEM:
            text.setProperty("muted", True)
        layout.addWidget(text)


class ChatTimeline(QScrollArea):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.content = QWidget()
        self.layout = QVBoxLayout(self.content)
        self.layout.setContentsMargins(8, 10, 8, 10)
        self.layout.setSpacing(10)
        self.layout.addStretch(1)
        self.setWidget(self.content)

    def append(self, role: ChatRole, content: str) -> None:
        text = str(content).strip()
        if not text:
            return
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        bubble = MessageBubble(role, text)
        if role == ChatRole.USER:
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
        elif role == ChatRole.SYSTEM:
            row_layout.addStretch(1)
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        else:
            row_layout.addWidget(BlackHoleIcon(34))
            row_layout.addSpacing(7)
            row_layout.addWidget(bubble)
            row_layout.addStretch(1)
        self.layout.insertWidget(self.layout.count() - 1, row)
        QTimer.singleShot(
            0,
            lambda: self.verticalScrollBar().setValue(
                self.verticalScrollBar().maximum()
            ),
        )

    def clear_messages(self) -> None:
        while self.layout.count() > 1:
            item = self.layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()


class StatusPanel(GlassCard):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, strong=True)
        self.setFixedWidth(255)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 24, 22, 24)
        layout.setSpacing(13)
        title = QLabel("ALFRED CORE")
        title.setProperty("sectionTitle", True)
        subtitle = QLabel("Sistema local")
        subtitle.setProperty("muted", True)
        self.orb = StatusOrb()
        orb_row = QHBoxLayout()
        orb_row.addStretch(1)
        orb_row.addWidget(self.orb)
        orb_row.addStretch(1)
        self.activity = QLabel("Pronto")
        self.activity.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.activity.setProperty("accent", True)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(8)
        layout.addLayout(orb_row)
        layout.addWidget(self.activity)
        layout.addSpacing(12)
        self.model = self._item(layout, "MODELO", "Carregando...")
        self.mode = self._item(layout, "MODO", "Verificando...")
        self.microphone = self._item(layout, "MICROFONE", "Pronto")
        self.authorizations = self._item(layout, "AUTORIZAÇÕES", "0 pendentes")
        self.resources = self._item(layout, "RECURSOS DA API", "CPU 0% · RAM 0 MB")
        layout.addStretch(1)

    @staticmethod
    def _item(layout: QVBoxLayout, title: str, value: str) -> QLabel:
        label = QLabel(title)
        label.setProperty("muted", True)
        label.setStyleSheet("font-size: 8pt; letter-spacing: 1px;")
        data = QLabel(value)
        data.setWordWrap(True)
        layout.addWidget(label)
        layout.addWidget(data)
        return data

    def set_status(self, status: DesktopStatus) -> None:
        self.orb.set_status(status)
        self.activity.setText(STATUS_LABELS[status])

    def set_animations_enabled(self, enabled: bool) -> None:
        if enabled:
            self.orb.timer.start(45)
        else:
            self.orb.timer.stop()
            self.orb.update()

    def sizeHint(self) -> QSize:
        return QSize(255, 620)
