from __future__ import annotations

import queue
import threading
import traceback
from dataclasses import dataclass
from typing import Any, Callable


TaskFunction = Callable[[], Any]
SuccessCallback = Callable[[Any], None]
ErrorCallback = Callable[[Exception], None]
FinallyCallback = Callable[[], None]
UICallback = Callable[..., None]


@dataclass(slots=True)
class _WorkItem:
    function: TaskFunction
    on_success: SuccessCallback | None = None
    on_error: ErrorCallback | None = None
    on_finally: FinallyCallback | None = None


@dataclass(slots=True)
class _CallbackItem:
    callback: UICallback
    arguments: tuple[Any, ...]


class BackgroundWorker:
    """
    Executa tarefas em uma única thread daemon.

    A thread de trabalho nunca chama Tkinter. Os resultados são colocados
    em uma fila e devem ser processados pela thread principal através de
    drain_callbacks().
    """

    def __init__(self) -> None:
        self._work_queue: queue.Queue[_WorkItem | None] = queue.Queue()
        self._callback_queue: queue.Queue[_CallbackItem] = queue.Queue()
        self._state_lock = threading.RLock()
        self._closed = False
        self._busy = False
        self._thread = threading.Thread(
            target=self._run,
            name="alfred-desktop-worker",
            daemon=True,
        )
        self._thread.start()

    @property
    def busy(self) -> bool:
        with self._state_lock:
            return self._busy

    @property
    def closed(self) -> bool:
        with self._state_lock:
            return self._closed

    def submit(
        self,
        function: TaskFunction,
        *,
        on_success: SuccessCallback | None = None,
        on_error: ErrorCallback | None = None,
        on_finally: FinallyCallback | None = None,
    ) -> None:
        if not callable(function):
            raise TypeError("function deve ser chamável.")

        with self._state_lock:
            if self._closed:
                raise RuntimeError("O worker do desktop já foi encerrado.")

        self._work_queue.put(
            _WorkItem(
                function=function,
                on_success=on_success,
                on_error=on_error,
                on_finally=on_finally,
            )
        )

    def drain_callbacks(
        self,
        *,
        maximum: int = 100,
    ) -> int:
        """
        Executa callbacks pendentes na thread que chamou este método.

        O AlfredDesktop chama este método periodicamente com root.after(),
        garantindo que toda alteração visual aconteça na thread do Tkinter.
        """
        if maximum < 1:
            raise ValueError("maximum deve ser maior ou igual a 1.")

        processed = 0

        while processed < maximum:
            try:
                item = self._callback_queue.get_nowait()
            except queue.Empty:
                break

            try:
                item.callback(*item.arguments)
            except Exception:
                traceback.print_exc()
            finally:
                self._callback_queue.task_done()

            processed += 1

        return processed

    def close(
        self,
        *,
        cancel_pending: bool = True,
        discard_callbacks: bool = False,
        wait: bool = False,
        timeout_seconds: float = 2.0,
    ) -> None:
        with self._state_lock:
            if self._closed:
                return
            self._closed = True

        if cancel_pending:
            self._discard_pending_work()

        if discard_callbacks:
            self._discard_pending_callbacks()

        self._work_queue.put(None)

        if wait and threading.current_thread() is not self._thread:
            self._thread.join(timeout=max(0.0, timeout_seconds))

    def _discard_pending_work(self) -> None:
        while True:
            try:
                self._work_queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._work_queue.task_done()

    def _discard_pending_callbacks(self) -> None:
        while True:
            try:
                self._callback_queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._callback_queue.task_done()

    def _run(self) -> None:
        while True:
            item = self._work_queue.get()

            if item is None:
                self._work_queue.task_done()
                return

            with self._state_lock:
                self._busy = True

            try:
                result = item.function()
            except Exception as error:
                if item.on_error is not None:
                    self._enqueue_callback(item.on_error, error)
            else:
                if item.on_success is not None:
                    self._enqueue_callback(item.on_success, result)
            finally:
                with self._state_lock:
                    self._busy = False

                if item.on_finally is not None:
                    self._enqueue_callback(item.on_finally)

                self._work_queue.task_done()

    def _enqueue_callback(
        self,
        callback: UICallback,
        *arguments: Any,
    ) -> None:
        self._callback_queue.put(
            _CallbackItem(
                callback=callback,
                arguments=arguments,
            )
        )