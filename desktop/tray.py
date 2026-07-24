from __future__ import annotations

import threading
from typing import Callable


class TrayController:
    """Ícone de bandeja opcional. Todas as ações são devolvidas ao Tkinter."""

    def __init__(
        self,
        *,
        on_open: Callable[[], None],
        on_toggle_voice: Callable[[], None],
        on_exit: Callable[[], None],
    ) -> None:
        self.on_open = on_open
        self.on_toggle_voice = on_toggle_voice
        self.on_exit = on_exit
        self._icon = None
        self._thread: threading.Thread | None = None
        self._available = False

    @property
    def available(self) -> bool:
        return self._available

    def start(self) -> bool:
        if self._thread is not None and self._thread.is_alive():
            return True
        try:
            import pystray
            from PIL import Image, ImageDraw
        except Exception:
            self._available = False
            return False

        image = Image.new("RGBA", (64, 64), (24, 31, 45, 255))
        draw = ImageDraw.Draw(image)
        draw.ellipse((5, 5, 59, 59), fill=(46, 125, 246, 255))
        draw.polygon(((32, 14), (17, 49), (24, 49), (28, 39), (36, 39), (40, 49), (47, 49)), fill="white")
        draw.rectangle((29, 32, 35, 36), fill=(46, 125, 246, 255))

        menu = pystray.Menu(
            pystray.MenuItem("Abrir Alfred", lambda *_: self.on_open(), default=True),
            pystray.MenuItem("Ativar/pausar voz contínua", lambda *_: self.on_toggle_voice()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Encerrar Alfred", lambda *_: self.on_exit()),
        )
        self._icon = pystray.Icon("alfred", image, "Alfred", menu)
        self._thread = threading.Thread(
            target=self._icon.run,
            name="alfred-tray",
            daemon=True,
        )
        self._available = True
        self._thread.start()
        return True

    def notify(self, title: str, message: str) -> None:
        icon = self._icon
        if icon is None:
            return
        try:
            icon.notify(message, title)
        except Exception:
            pass

    def stop(self) -> None:
        icon = self._icon
        self._icon = None
        self._available = False
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
