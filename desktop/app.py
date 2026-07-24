from __future__ import annotations

import sys

from app.config import settings


def main() -> int:
    try:
        from desktop.qt_window import AlfredDesktopWindow
        from PySide6.QtCore import Qt
        from PySide6.QtWidgets import QApplication, QMessageBox
    except ImportError as error:
        print(
            "PySide6 não está instalado. Execute: pip install -r requirements.txt",
            file=sys.stderr,
        )
        print(str(error), file=sys.stderr)
        return 1

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    application = QApplication.instance() or QApplication(sys.argv)
    application.setApplicationName("Alfred")
    application.setOrganizationName("Alfred")
    application.setStyle("Fusion")

    try:
        window = AlfredDesktopWindow(settings)
    except Exception as error:
        QMessageBox.critical(
            None,
            "Falha ao iniciar o Alfred",
            str(error),
        )
        print(
            f"Falha ao iniciar o Alfred Desktop: {error}",
            file=sys.stderr,
        )
        return 1

    if window.preferences.start_minimized:
        window.hide()
    else:
        window.show()
    return int(application.exec())


if __name__ == "__main__":
    raise SystemExit(main())
