"""Screenshot OCR: select a region, read it, copy the text.

The region selector is the desktop's own screenshot tool, so the window only
appears afterwards, showing the captured image beside the recognised text. The
text is already on the clipboard by then; the window is for checking and
editing it.
"""

from __future__ import annotations

# Imported before Qt so a missing `gui` extra ends with an instruction, not a traceback.
from . import ui as _ui  # noqa: F401,E402  isort: skip

import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .desktop import capture, copy_text
from .ui import theme
from .ui.widgets import Badge, button, label, row


class ResultWindow(QWidget):
    def __init__(self, result: dict, image: Path | None = None, copied: str | None = None):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle("Intel NPU Screenshot OCR")
        self.resize(900, 540)
        self.setMinimumSize(560, 360)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        self.state = Badge("Copied to clipboard" if copied else "Not copied", "ok" if copied else "warn")
        layout.addLayout(row(label("Screenshot text", "pageTitle"), None, self.state))
        regions = result.get("npu_regions", 0)
        layout.addWidget(label(
            f"{regions} text region{'s' if regions != 1 else ''} found on the NPU · "
            "text read with Tesseract (English and Arabic)",
            "pageSubtitle",
        ))

        splitter = QSplitter(Qt.Orientation.Horizontal)
        if image is not None and image.exists():
            preview = QLabel()
            preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
            preview.setObjectName("card")
            pixmap = QPixmap(str(image))
            preview.setPixmap(pixmap.scaled(380, 420, Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
            preview.setMinimumWidth(200)
            splitter.addWidget(preview)
        self.text = QPlainTextEdit(result.get("text", ""))
        self.text.setObjectName("transcript")
        splitter.addWidget(self.text)
        splitter.setStretchFactor(splitter.count() - 1, 1)
        layout.addWidget(splitter, 1)
        layout.addLayout(row(label("Edit the text if needed, then copy it again.", "hint"), None,
                             button("Close", self.close), button("Copy text", self.copy, primary=True)))
        QShortcut(QKeySequence("Escape"), self, self.close)
        QShortcut(QKeySequence.StandardKey.Copy, self.text, self.copy_selection_or_all)

    def copy(self):
        content = self.text.toPlainText().strip()
        if not content:
            return
        try:
            copy_text(content)
            self.state.set("Copied to clipboard", "ok")
        except Exception as exc:
            QMessageBox.critical(self, "Clipboard unavailable", str(exc))

    def copy_selection_or_all(self):
        selected = self.text.textCursor().selectedText().replace(" ", "\n")
        if selected:
            copy_text(selected)
            self.state.set("Selection copied", "ok")
        else:
            self.copy()


def _app() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Intel NPU Screenshot OCR")
    app.setDesktopFileName("intel-npu-ocr")
    theme.apply(app)
    return app


def main():
    with tempfile.NamedTemporaryFile(prefix="intel-npu-ocr-", suffix=".png") as handle:
        image = Path(handle.name)
        try:
            capture(image, region=True)
        except Exception as exc:
            _app()
            QMessageBox.critical(None, "Screenshot failed", str(exc))
            return
        if not image.stat().st_size:
            return  # the selection was cancelled
        app = _app()
        try:
            from .ocr import extract_text

            result = extract_text(image)
        except Exception as exc:
            QMessageBox.critical(None, "OCR failed", str(exc))
            return
        copied = None
        try:
            copied = copy_text(result["text"])
        except Exception:
            pass
        window = ResultWindow(result, image, copied)
        window.show()
        app.exec()
