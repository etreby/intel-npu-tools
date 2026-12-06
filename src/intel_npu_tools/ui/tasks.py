"""Run NPU work on a worker thread and deliver the result on the GUI thread.

Compiling a model takes seconds and a transcription takes tenths of one, which
is long enough that doing it on the event loop would freeze the window mid-click.
Results cross back through a queued signal, so `done` and `always` always run on
the GUI thread: Qt widgets are not thread-safe, and a worker touching one
directly crashes at random rather than every time.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, Signal


class TaskRunner(QObject):
    """Owns the background work for one window.

    `started` and `finished` drive the busy indicator and status line.
    `on_error(title, message)` shows a failure; it is a plain attribute so tests
    can replace the modal dialog with something that does not block.
    """

    started = Signal(str)
    finished = Signal(str, float, bool)  # description, seconds, succeeded
    _delivered = Signal(object)

    def __init__(self, parent=None, on_error: Callable[[str, str], None] | None = None):
        super().__init__(parent)
        self.on_error = on_error or self._dialog
        self.running = 0
        self._delivered.connect(self._deliver, Qt.ConnectionType.QueuedConnection)

    def run(
        self,
        description: str,
        work: Callable[[], Any],
        done: Callable[[Any], None] | None = None,
        always: Callable[[], None] | None = None,
    ) -> None:
        """Run `work` off the GUI thread.

        `always` runs whether the work succeeded or failed, and even when `done`
        itself raises. Anything that disables a control before starting needs
        it: without it one transient failure (an unplugged microphone, a model
        that will not compile) left the record button disabled for the life of
        the window.
        """
        self.running += 1
        self.started.emit(description)

        def worker():
            began = time.perf_counter()
            try:
                result, ok = work(), True
            except Exception as exc:  # shown to the user, not lost in a thread
                result, ok = exc, False
            self._delivered.emit((description, time.perf_counter() - began, ok, result, done, always))

        threading.Thread(target=worker, daemon=True).start()

    def _deliver(self, payload):
        description, elapsed, ok, result, done, always = payload
        self.running -= 1
        try:
            if ok:
                if done:
                    done(result)
            else:
                self.on_error(description, str(result))
        except Exception as exc:  # a broken result handler is still a failure to report
            ok = False
            self.on_error(description, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if always:
                    always()
            finally:
                self.finished.emit(description, elapsed, ok)

    @staticmethod
    def _dialog(title: str, message: str):
        from PySide6.QtWidgets import QApplication, QMessageBox

        QMessageBox.critical(QApplication.activeWindow(), title, message)
