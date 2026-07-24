from __future__ import annotations

from dataclasses import dataclass

from desktop.preferences import DesktopPreferences


@dataclass(frozen=True, slots=True)
class ThemePalette:
    mode: str
    accent: str
    accent_hover: str
    text: str
    muted: str
    panel: str
    panel_strong: str
    panel_soft: str
    border: str
    input: str
    danger: str
    success: str


def _mix(color: str, target: str, amount: float) -> str:
    source_values = tuple(int(color[index : index + 2], 16) for index in (1, 3, 5))
    target_values = tuple(int(target[index : index + 2], 16) for index in (1, 3, 5))
    values = tuple(
        round(source + (destination - source) * amount)
        for source, destination in zip(source_values, target_values)
    )
    return "#" + "".join(f"{value:02X}" for value in values)


def theme_palette(preferences: DesktopPreferences) -> ThemePalette:
    mode = preferences.theme_mode
    if mode == "system":
        mode = "dark"
    accent = DesktopPreferences._color(
        preferences.accent_color,
        "#79A7FF",
    )
    alpha = round(255 * preferences.panel_opacity / 100)
    soft_alpha = max(12, round(alpha * 0.48))
    if mode == "light":
        return ThemePalette(
            mode="light",
            accent=accent,
            accent_hover=_mix(accent, "#000000", 0.14),
            text="#171B29",
            muted="#62697B",
            panel=f"rgba(255, 255, 255, {alpha})",
            panel_strong=f"rgba(255, 255, 255, {min(218, alpha + 24)})",
            panel_soft=f"rgba(255, 255, 255, {soft_alpha})",
            border="rgba(255, 255, 255, 110)",
            input=f"rgba(255, 255, 255, {min(205, alpha + 42)})",
            danger="#FF5D78",
            success="#2BCB91",
        )
    return ThemePalette(
        mode="dark",
        accent=accent,
        accent_hover=_mix(accent, "#FFFFFF", 0.16),
        text="#F5F7FF",
        muted="#AAB2C8",
        panel=f"rgba(16, 21, 36, {alpha})",
        panel_strong=f"rgba(9, 14, 27, {min(205, alpha + 26)})",
        panel_soft=f"rgba(28, 35, 56, {soft_alpha})",
        border="rgba(255, 255, 255, 28)",
        input=f"rgba(8, 13, 25, {min(190, alpha + 48)})",
        danger="#FF6B83",
        success="#49D7A2",
    )


def build_stylesheet(preferences: DesktopPreferences) -> str:
    palette = theme_palette(preferences)
    return f"""
    * {{
        font-family: "Segoe UI Variable", "Segoe UI";
        font-size: 10pt;
        color: {palette.text};
        outline: none;
    }}
    QWidget {{
        background: transparent;
    }}
    QFrame[glassCard="true"], QFrame[strongCard="true"],
    QFrame[messageRole="user"], QFrame[messageRole="assistant"],
    QFrame[messageRole="system"], QScrollArea, QScrollArea > QWidget,
    QAbstractScrollArea::viewport {{
        background: transparent;
        border: none;
    }}
    QLabel[muted="true"] {{
        color: {palette.muted};
    }}
    QLabel[title="true"] {{
        font-size: 22pt;
        font-weight: 650;
    }}
    QLabel[sectionTitle="true"] {{
        font-size: 14pt;
        font-weight: 650;
    }}
    QLabel[accent="true"] {{
        color: {palette.accent};
        font-weight: 650;
    }}
    QPushButton {{
        min-height: 38px;
        padding: 0 10px;
        border: none;
        background: transparent;
    }}
    QPushButton:hover {{
        color: {palette.accent};
    }}
    QPushButton:pressed {{
        color: {palette.accent_hover};
    }}
    QPushButton[primary="true"] {{
        background: transparent;
        color: {palette.accent};
        border: none;
        font-weight: 650;
    }}
    QPushButton[primary="true"]:hover {{
        color: {palette.accent_hover};
    }}
    QPushButton[danger="true"] {{
        color: {palette.danger};
    }}
    QPushButton[nav="true"] {{
        min-height: 46px;
        text-align: left;
        padding-left: 18px;
        border: none;
        background: transparent;
    }}
    QPushButton[nav="true"]:hover {{
        color: {palette.accent};
    }}
    QPushButton[nav="true"][active="true"] {{
        color: {palette.accent};
        border-left: 2px solid {palette.accent};
        padding-left: 16px;
        background: transparent;
        font-weight: 650;
    }}
    QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QListWidget,
    QTableWidget {{
        background: transparent;
        border: none;
        border-bottom: 1px solid {palette.border};
        border-radius: 0;
        padding: 9px;
        selection-background-color: {palette.accent};
    }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus {{
        border-bottom: 1px solid {palette.accent};
    }}
    QComboBox QAbstractItemView {{
        background: {palette.panel_strong};
        border: none;
        selection-background-color: {palette.accent};
    }}
    QHeaderView::section {{
        background: transparent;
        border: none;
        border-bottom: 1px solid {palette.border};
        padding: 9px;
        font-weight: 650;
    }}
    QTableWidget {{
        gridline-color: transparent;
    }}
    QTableWidget::item:selected, QListWidget::item:selected {{
        color: {palette.accent};
        background: transparent;
    }}
    QScrollBar:vertical {{
        width: 8px;
        border: none;
        background: transparent;
    }}
    QScrollBar::handle:vertical {{
        min-height: 30px;
        border-radius: 4px;
        background: rgba(121, 167, 255, 80);
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}
    QSlider::groove:horizontal {{
        height: 2px;
        background: {palette.border};
    }}
    QSlider::handle:horizontal {{
        width: 12px;
        margin: -5px 0;
        border-radius: 6px;
        background: {palette.accent};
    }}
    QCheckBox::indicator {{
        width: 16px;
        height: 16px;
        border: 1px solid {palette.muted};
        border-radius: 4px;
        background: transparent;
    }}
    QCheckBox::indicator:checked {{
        background: {palette.accent};
        border-color: {palette.accent};
    }}
    QToolTip {{
        color: {palette.text};
        background: {palette.panel_strong};
        border: none;
        padding: 6px;
    }}
    """
