"""Quick dictation: one big button, Whisper on the NPU, result on the clipboard.

Opened from a keyboard shortcut, so it does one thing. The model loads in the
background while the window appears; the button enables itself when it is ready.
Every transcript is appended to the history file as well as copied.
"""

from __future__ import annotations

# Imported before Qt so a missing `gui` extra ends with an instruction, not a traceback.
from . import ui as _ui  # noqa: F401,E402  isort: skip

import sys
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QApplication, QPlainTextEdit, QVBoxLayout, QWidget

from .desktop import copy_text
from .paths import HISTORY_FILE, WHISPER_MODEL
from .ui import theme
from .ui.recorder import Recorder, format_elapsed
from .ui.tasks import TaskRunner
from .ui.widgets import Badge, button, label, row, set_primary

IDLE_HINT = "Press Record or Ctrl+R. The transcript is copied to the clipboard."


class SpeechApp(QWidget):
    def __init__(self, on_error=None, load_model=True):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Intel NPU Speech to Text")
        self.resize(640, 480)
        self.setMinimumSize(480, 380)
        self.tasks = TaskRunner(self, on_error)
        self.recorder = Recorder("intel-npu-speech-")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        self.state = Badge("Loading model…", "busy")
        layout.addLayout(row(label("Speech to Text", "pageTitle"), None, self.state))
        layout.addWidget(label(f"Whisper on Intel AI Boost · {WHISPER_MODEL.name} · private, offline", "pageSubtitle"))

        self.record_button = button("Record", self.toggle, primary=True, name="recordButton")
        self.record_button.setEnabled(False)
        QShortcut(QKeySequence("Ctrl+R"), self, self.toggle)
        QShortcut(QKeySequence("Escape"), self, self.close)
        self.timer_label = label("Starting…", "sectionTitle")
        self.hint = label("Loading the speech model on the NPU…", "hint", wrap=True)
        side = QVBoxLayout()
        side.setSpacing(4)
        side.addStretch(1)
        side.addWidget(self.timer_label)
        side.addWidget(self.hint)
        side.addStretch(1)
        layout.addLayout(row(self.record_button, side, spacing=18, stretch_at=1))

        self.text = QPlainTextEdit()
        self.text.setObjectName("transcript")
        self.text.setPlaceholderText("Your words appear here.")
        layout.addWidget(self.text, 1)
        layout.addLayout(row(None, button("Copy", self.copy)))

        self.ticker = QTimer(self)
        self.ticker.setInterval(250)
        self.ticker.timeout.connect(lambda: self.timer_label.setText(f"● {format_elapsed(self.recorder.elapsed)}"))
        if load_model:
            self.load()

    def load(self):
        def work():
            from .audio import pipeline

            pipeline()

        def done(_):
            self.ready()

        self.tasks.run("Loading the speech model", work, done)
        self.tasks.finished.connect(self._failed_load)

    def _failed_load(self, description, _elapsed, ok):
        if description == "Loading the speech model" and not ok:
            self.state.set("Model error", "bad")
            self.hint.setText("The speech model could not be loaded. Check intel-npu-info.")

    def ready(self):
        self.record_button.setEnabled(True)
        self.state.set("Ready", "ok")
        self.timer_label.setText("Ready to record")
        self.hint.setText(IDLE_HINT)

    def toggle(self):
        if not self.record_button.isEnabled():
            return
        if not self.recorder.active:
            try:
                self.recorder.start()
            except FileNotFoundError:
                self.tasks.on_error("Recording unavailable", "pw-record was not found. Install pipewire-utils.")
                return
            self.record_button.setText("Stop")
            set_primary(self.record_button, danger=True)
            self.state.set("Recording", "bad")
            self.hint.setText("Speak now. Press Stop (or Ctrl+R) when you are done.")
            self.ticker.start()
            return
        path = self.recorder.stop()
        self.ticker.stop()
        self.record_button.setText("Record")
        set_primary(self.record_button, True)
        self.record_button.setEnabled(False)
        self.state.set("Transcribing", "busy")
        self.timer_label.setText("Transcribing…")
        self.hint.setText("Transcribing on Intel AI Boost…")

        def work():
            from .audio import decode_audio, transcribe

            result = transcribe(decode_audio(path))
            HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
            with HISTORY_FILE.open("a", encoding="utf-8") as history:
                history.write(f"\n[{datetime.now().isoformat(timespec='seconds')}]\n{result}\n")
            return result

        def done(result):
            self.text.setPlainText(result)
            try:
                copy_text(result)
                self.state.set("Copied", "ok")
            except Exception as exc:
                self.tasks.on_error("Clipboard unavailable", str(exc))

        def always():
            self.recorder.discard()
            self.record_button.setEnabled(True)
            if self.state.text() == "Transcribing":
                self.state.set("Ready", "ok")
            self.timer_label.setText("Ready to record")
            self.hint.setText(IDLE_HINT)

        self.tasks.run("Transcription", work, done, always)

    def copy(self):
        content = self.text.toPlainText().strip()
        if content:
            copy_text(content)
            self.state.set("Copied", "ok")

    def closeEvent(self, event):
        self.recorder.abort()
        super().closeEvent(event)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Intel NPU Speech to Text")
    app.setDesktopFileName("intel-npu-speech")
    theme.apply(app)
    window = SpeechApp()
    window.show()
    sys.exit(app.exec())
