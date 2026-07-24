from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot


class WorkerSignals(QObject):
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()


class FunctionWorker(QRunnable):
    def __init__(
        self,
        function: Callable[[], Any],
    ) -> None:
        super().__init__()
        self.function = function
        self.signals = WorkerSignals()

    @Slot()
    def run(self) -> None:
        try:
            result = self.function()
        except Exception as error:
            self.signals.failed.emit(error)
        else:
            self.signals.succeeded.emit(result)
        finally:
            self.signals.finished.emit()


class AsyncRunner(QObject):
    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.pool = QThreadPool.globalInstance()
        self._workers: set[FunctionWorker] = set()

    def submit(
        self,
        function: Callable[[], Any],
        *,
        on_success: Callable[[object], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        on_finally: Callable[[], None] | None = None,
    ) -> FunctionWorker:
        worker = FunctionWorker(function)
        self._workers.add(worker)
        if on_success is not None:
            worker.signals.succeeded.connect(on_success)
        if on_error is not None:
            worker.signals.failed.connect(on_error)
        if on_finally is not None:
            worker.signals.finished.connect(on_finally)
        worker.signals.finished.connect(lambda: self._workers.discard(worker))
        self.pool.start(worker)
        return worker

    def wait(self, timeout_ms: int = 3500) -> bool:
        return self.pool.waitForDone(timeout_ms)
