"""A control panel for exercising and configuring the whole toolkit.

The two focused applications stay separate: `intel-npu-speech` and
`intel-npu-ocr` exist to do one thing quickly from a keyboard shortcut, and a
navigation window behind those shortcuts would make dictation slower for no
benefit. This is the other shape: somewhere to try every feature, see what the
NPU is doing, and change the settings that used to be environment variables.

Layout: a sidebar of sections (Overview, Voice, Screen, Search, Settings), one
page per section, and a status line with a busy indicator along the bottom.
Every operation that touches the NPU runs through `TaskRunner`, off the GUI
thread.
"""

from __future__ import annotations

# Imported before Qt so a missing `gui` extra ends with an instruction, not a traceback.
from . import ui as _ui  # noqa: F401,E402  isort: skip

import html
import sys
import tempfile
from pathlib import Path

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import config
from .desktop import copy_text, summary
from .paths import (
    DATA_DIR,
    DEFAULT_WHISPER_MODEL,
    EMBEDDING_MODEL,
    MODEL_DIR,
    OCR_MODEL_DIR,
    RERANK_MODEL,
    SEMANTIC_DB,
    WHISPER_MODEL,
)
from .ui import theme
from .ui.recorder import Recorder, format_elapsed
from .ui.tasks import TaskRunner
from .ui.widgets import Badge, Card, Page, StatTile, button, label, row, set_primary

SECTIONS = ["Overview", "Voice", "Screen", "Search", "Settings"]


def _model_choices() -> list[str]:
    """Whisper directories actually present, so the picker cannot offer a lie."""
    try:
        found = sorted(
            entry.name
            for entry in MODEL_DIR.iterdir()
            if entry.is_dir() and entry.name.startswith("whisper-")
        )
    except OSError:
        found = []
    return found or [DEFAULT_WHISPER_MODEL]


def _models() -> list[tuple[str, Path]]:
    return [
        ("Speech", WHISPER_MODEL),
        ("Embedding", EMBEDDING_MODEL),
        ("Reranker", RERANK_MODEL),
        ("OCR", OCR_MODEL_DIR),
    ]


def _scroll(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidget(widget)
    return area


class Panel(QMainWindow):
    def __init__(self, on_error=None):
        super().__init__()
        self.setWindowTitle("Intel NPU Control Panel")
        self.resize(1060, 720)
        self.setMinimumSize(860, 580)
        self.tasks = TaskRunner(self, on_error)
        self.recorder = Recorder("intel-npu-panel-")
        self._status_message = "Ready"

        root = QWidget()
        root.setObjectName("root")
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)
        self.setCentralWidget(root)

        body.addWidget(self._sidebar())
        self.pages = QStackedWidget()
        body.addWidget(self.pages, 1)
        # Built before the pages: a page may start work while being built, and
        # the runner's signals drive this bar.
        outer.addWidget(self._status_bar())

        self.pages.addWidget(_scroll(self._overview_page()))
        self.pages.addWidget(self._voice_page())
        self.pages.addWidget(self._screen_page())
        self.pages.addWidget(self._search_page())
        self.pages.addWidget(_scroll(self._settings_page()))
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)

        for index in range(len(SECTIONS)):
            QShortcut(QKeySequence(f"Ctrl+{index + 1}"), self, lambda i=index: self.nav.setCurrentRow(i))

        self.refresh_overview()

    # ---------------------------------------------------------------- chrome

    def _sidebar(self) -> QWidget:
        side = QFrame()
        side.setObjectName("sidebar")
        side.setFixedWidth(210)
        layout = QVBoxLayout(side)
        layout.setContentsMargins(14, 20, 14, 16)
        layout.setSpacing(4)
        layout.addWidget(label("Intel NPU", "brand"))
        layout.addWidget(label("Intel AI Boost toolkit", "brandSub"))
        layout.addSpacing(18)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setCursor(Qt.CursorShape.PointingHandCursor)
        for name in SECTIONS:
            item = QListWidgetItem(name)
            item.setSizeHint(QSize(0, 38))
            self.nav.addItem(item)
        layout.addWidget(self.nav, 1)
        self.npu_badge = Badge("Checking…", "neutral")
        layout.addWidget(self.npu_badge, 0, Qt.AlignmentFlag.AlignLeft)
        return side

    def _status_bar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("statusBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 6, 16, 6)
        self.status_label = label("Ready", "statusText")
        layout.addWidget(self.status_label, 1)
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setFixedWidth(140)
        self.busy.setTextVisible(False)
        self.busy.hide()
        layout.addWidget(self.busy)
        self.tasks.started.connect(self._task_started)
        self.tasks.finished.connect(self._task_finished)
        return bar

    def status(self) -> str:
        return self._status_message

    def set_status(self, message: str) -> None:
        self._status_message = message
        self.status_label.setText(message)

    def _task_started(self, description: str):
        self.set_status(f"{description}…")
        self.busy.show()

    def _task_finished(self, description: str, elapsed: float, ok: bool):
        if not self.tasks.running:
            self.busy.hide()
        if ok:
            # A done handler may already have written a more useful line.
            if self._status_message == f"{description}…":
                self.set_status(f"{description} — done in {elapsed:.2f}s")
        else:
            self.set_status(f"{description} — failed")

    def _run(self, description, work, done=None, always=None):
        self.tasks.run(description, work, done, always)

    def _copy(self, content: str):
        content = content.strip()
        if not content:
            return
        try:
            self.set_status(f"Copied to the clipboard using {copy_text(content)}")
        except Exception as exc:
            self.tasks.on_error("Clipboard unavailable", str(exc))

    # -------------------------------------------------------------- overview

    def _overview_page(self) -> QWidget:
        page = Page("Overview", "What the NPU, its models and the desktop integration look like right now.")
        page.header.add_action(button("Copy report", lambda: self._copy(self.report)))
        page.header.add_action(button("Refresh", self.refresh_overview))
        self.report = ""

        grid = QGridLayout()
        grid.setSpacing(12)
        self.tiles = {}
        for index, (key, caption) in enumerate(
            [
                ("npu", "NPU"),
                ("driver", "Driver"),
                ("openvino", "OpenVINO"),
                ("models", "Models"),
                ("index", "Search index"),
                ("documents", "Documents"),
            ]
        ):
            tile = StatTile(caption)
            self.tiles[key] = tile
            grid.addWidget(tile, index // 3, index % 3)
        page.add(grid)

        models = Card("Models", "Downloaded with scripts/download-models.py.")
        self.model_rows = QGridLayout()
        self.model_rows.setHorizontalSpacing(14)
        self.model_rows.setVerticalSpacing(8)
        models.add(self.model_rows)
        page.add(models)

        lower = QHBoxLayout()
        lower.setSpacing(12)
        self.desktop_card = Card("Desktop integration")
        self.desktop_rows = QGridLayout()
        self.desktop_rows.setHorizontalSpacing(14)
        self.desktop_card.add(self.desktop_rows)
        self.desktop_card.body.addStretch(1)
        lower.addWidget(self.desktop_card, 1)
        self.paths_card = Card("Paths")
        self.paths_rows = QGridLayout()
        self.paths_rows.setHorizontalSpacing(14)
        self.paths_card.add(self.paths_rows)
        self.paths_card.body.addStretch(1)
        lower.addWidget(self.paths_card, 1)
        page.add(lower)
        page.layout_.addStretch(1)
        return page

    @staticmethod
    def _fill(grid: QGridLayout, rows: list[tuple]):
        while grid.count():
            item = grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for index, entry in enumerate(rows):
            grid.addWidget(label(entry[0], "muted"), index, 0, Qt.AlignmentFlag.AlignTop)
            if len(entry) > 2 and entry[2]:
                grid.addWidget(Badge(*entry[2]), index, 1, Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            text = str(entry[1])
            value = label(text, wrap=True, selectable=True)
            if isinstance(entry[1], Path):
                value.setText(entry[1].name if entry[1].name else text)
                value.setToolTip(text)
            grid.addWidget(value, index, 2)
        grid.setColumnStretch(2, 1)

    def refresh_overview(self):
        def work():
            # Reported, not raised. This runs when the window opens, and a
            # machine with no working OpenVINO should see a description of the
            # problem rather than a modal error before anything else.
            info = {"devices": {}, "npu": {}, "openvino": None, "error": None}
            try:
                import openvino as ov

                core = ov.Core()
                info["openvino"] = ov.__version__
                info["devices"] = {
                    name: core.get_property(name, "FULL_DEVICE_NAME") for name in core.available_devices
                }
                if "NPU" in core.available_devices:
                    for key, prop in (
                        ("architecture", "DEVICE_ARCHITECTURE"),
                        ("driver", "NPU_DRIVER_VERSION"),
                        ("compiler", "NPU_COMPILER_VERSION"),
                        ("precisions", "OPTIMIZATION_CAPABILITIES"),
                    ):
                        try:
                            info["npu"][key] = core.get_property("NPU", prop)
                        except Exception:
                            info["npu"][key] = None
            except Exception as exc:
                info["error"] = str(exc)
            try:
                from .semantic import SemanticIndex

                info["index"] = SemanticIndex().status() if SEMANTIC_DB.exists() else None
            except Exception:
                info["index"] = None
            try:
                from .documents import ocr_backend

                info["documents"] = ocr_backend()
            except Exception:
                info["documents"] = "unavailable"
            info["desktop"] = summary()
            return info

        self._run("Checking the NPU", work, self._show_overview)

    def _show_overview(self, info: dict):
        npu, devices = info["npu"], info["devices"]
        has_npu = "NPU" in devices
        self.tiles["npu"].set(
            devices.get("NPU", "Not found"),
            f"architecture {npu.get('architecture')}" if has_npu else "Check the driver with intel-npu-info.",
            ("Online", "ok") if has_npu else ("Missing", "bad"),
        )
        self.npu_badge.set("● NPU online" if has_npu else "● NPU missing", "ok" if has_npu else "bad")
        self.tiles["driver"].set(
            str(npu.get("driver") or "—"),
            f"compiler {npu.get('compiler')}" if npu.get("compiler") else "",
        )
        self.tiles["openvino"].set(
            (info["openvino"] or "unavailable").split("-")[0],
            info["error"] or f"{len(devices)} device(s): {', '.join(devices) or 'none'}",
            None if info["openvino"] else ("Error", "bad"),
        )
        present = sum(path.exists() for _, path in _models())
        self.tiles["models"].set(
            f"{present} / {len(_models())}",
            "installed",
            ("Complete", "ok") if present == len(_models()) else ("Incomplete", "warn"),
        )
        index = info.get("index")
        if index:
            self.tiles["index"].set(f"{index['files']:,} files", f"{index['chunks']:,} passages in {len(index['roots'])} folder(s)")
        else:
            self.tiles["index"].set("Empty", "Index a folder on the Search page.")
        backend = str(info.get("documents") or "unavailable")
        self.tiles["documents"].set(
            backend.split(" ")[0],
            "PDF, Office and image indexing" if not backend.startswith("unavailable") else "pip install liteparse to enable",
            ("On", "ok") if not backend.startswith("unavailable") else ("Off", "neutral"),
        )

        self._fill(
            self.model_rows,
            [
                (name, path, ("Present", "ok") if path.exists() else ("Missing", "bad"))
                for name, path in _models()
            ],
        )
        desktop = info["desktop"]
        self._fill(
            self.desktop_rows,
            [
                ("Session", f"{desktop['desktop']} ({desktop['session']})"),
                (
                    "Screenshot",
                    ", ".join(desktop["capture"]) or "install spectacle, gnome-screenshot, cosmic-screenshot or grim",
                    ("OK", "ok") if desktop["capture"] else ("None", "bad"),
                ),
                (
                    "Clipboard",
                    ", ".join(desktop["clipboard"]) or "install wl-clipboard, xclip or xsel",
                    ("OK", "ok") if desktop["clipboard"] else ("None", "bad"),
                ),
            ],
        )
        self._fill(
            self.paths_rows,
            [
                ("Data", str(DATA_DIR)),
                ("Index", f"{SEMANTIC_DB.name}{'' if SEMANTIC_DB.exists() else ' (not created yet)'}"),
                ("Settings", Path(config.settings_path()).name),
            ],
        )

        lines = [f"OpenVINO {info['openvino'] or 'unavailable'}"]
        lines += [f"{name:5s} {full}" for name, full in devices.items()]
        lines += [f"NPU {key:12s} {value}" for key, value in npu.items()]
        lines += [f"model {name:10s} {'present' if path.exists() else 'missing'} {path}" for name, path in _models()]
        lines += [
            f"desktop {desktop['desktop']} ({desktop['session']})",
            f"capture {', '.join(desktop['capture']) or 'none'}",
            f"clipboard {', '.join(desktop['clipboard']) or 'none'}",
            f"documents {backend}",
        ]
        self.report = "\n".join(lines)

    # ----------------------------------------------------------------- voice

    def _voice_page(self) -> QWidget:
        page = Page("Voice", "Dictate or transcribe a file with Whisper on the NPU. Nothing leaves this machine.")
        self.model_badge = Badge(f"model  {WHISPER_MODEL.name}", "neutral")
        page.header.add_action(self.model_badge)

        controls = Card()
        layout = QHBoxLayout()
        layout.setSpacing(18)
        self.record_button = button("Record", self.toggle_record, primary=True, name="recordButton")
        self.record_button.setToolTip("Start recording (Ctrl+R)")
        QShortcut(QKeySequence("Ctrl+R"), self, self.toggle_record)
        layout.addWidget(self.record_button)
        text = QVBoxLayout()
        text.setSpacing(4)
        self.record_title = label("Ready to record", "sectionTitle")
        self.record_hint = label(
            "Uses the system default microphone. The transcript is copied to the clipboard.", "hint", wrap=True
        )
        text.addStretch(1)
        text.addWidget(self.record_title)
        text.addWidget(self.record_hint)
        text.addStretch(1)
        layout.addLayout(text, 1)
        layout.addWidget(button("Transcribe a file…", self.transcribe_file))
        controls.add(layout)
        page.add(controls)

        self.voice_out = QPlainTextEdit()
        self.voice_out.setObjectName("transcript")
        self.voice_out.setPlaceholderText("Your transcript appears here.")
        page.add(self.voice_out, 1)
        page.add(row(None, button("Clear", self.voice_out.clear, name="ghost"),
                     button("Copy", lambda: self._copy(self.voice_out.toPlainText()))))

        self.record_timer = QTimer(self)
        self.record_timer.setInterval(250)
        self.record_timer.timeout.connect(
            lambda: self.record_title.setText(f"Recording  {format_elapsed(self.recorder.elapsed)}")
        )
        return page

    def toggle_record(self):
        if not self.record_button.isEnabled():
            return
        if not self.recorder.active:
            try:
                self.recorder.start()
            except FileNotFoundError:
                self.tasks.on_error("Recording unavailable", "pw-record was not found. Install pipewire-utils.")
                return
            self.record_button.setText("Stop")
            self.record_button.setToolTip("Stop and transcribe (Ctrl+R)")
            set_primary(self.record_button, danger=True)
            self.record_hint.setText("Speak now. Press Stop when you are done.")
            self.record_timer.start()
            self.set_status("Recording…")
            return
        path = self.recorder.stop()
        self.record_timer.stop()
        self.record_button.setText("Record")
        set_primary(self.record_button, True)
        self.record_button.setEnabled(False)
        self.record_title.setText("Transcribing…")

        def work():
            from .audio import decode_audio, transcribe

            return transcribe(decode_audio(Path(path)))

        def done(result):
            self.voice_out.setPlainText(result)
            self._copy(result)

        def always():
            self.record_button.setEnabled(True)
            self.record_title.setText("Ready to record")
            self.record_hint.setText(
                "Uses the system default microphone. The transcript is copied to the clipboard."
            )
            self.recorder.discard()

        self._run("Transcribing on the NPU", work, done, always)

    def transcribe_file(self):
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Choose an audio file", "", "Audio (*.wav *.mp3 *.m4a *.flac *.ogg *.webm *.opus);;All files (*)"
        )
        if not chosen:
            return

        def work():
            from .audio import transcribe_file

            return transcribe_file(Path(chosen))

        self._run(f"Transcribing {Path(chosen).name}", work, self.voice_out.setPlainText)

    # ---------------------------------------------------------------- screen

    def _screen_page(self) -> QWidget:
        page = Page(
            "Screen",
            "Turn what is on screen into text an agent can read, at a fraction of an image's token cost.",
        )
        controls = Card()
        self.detail = QComboBox()
        self.detail.addItems(["text", "lines", "words"])
        self.detail.setCurrentText("lines")
        self.detail.setToolTip("text: plain text · lines: text with positions · words: per-word boxes")
        controls.add(
            row(
                button("Capture monitor", lambda: self.read_screen(None), primary=True),
                button("Read an image…", self.read_image),
                None,
                label("Detail", "muted"),
                self.detail,
            )
        )
        page.add(controls)

        self.screen_stats = QHBoxLayout()
        self.screen_stats.setSpacing(8)
        self.screen_badges = [Badge("", "neutral") for _ in range(3)]
        for badge in self.screen_badges:
            badge.hide()
            self.screen_stats.addWidget(badge)
        self.screen_stats.addStretch(1)
        page.add(self.screen_stats)

        self.screen_out = QPlainTextEdit()
        self.screen_out.setObjectName("mono")
        self.screen_out.setPlaceholderText("Captured text appears here.")
        page.add(self.screen_out, 1)
        page.add(
            row(
                label(
                    "Reads with Tesseract, not the NPU, and reports text only: no widget types, states "
                    "or anything off-screen. For web pages, a browser's accessibility tree is better.",
                    "hint",
                    wrap=True,
                ),
                button("Copy", lambda: self._copy(self.screen_out.toPlainText())),
                stretch_at=0,
            )
        )
        return page

    def read_image(self):
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Choose an image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff);;All files (*)"
        )
        if chosen:
            self.read_screen(Path(chosen))

    def read_screen(self, path):
        detail = self.detail.currentText()

        def work():
            from .ocr import capture_current_monitor, structured_text

            if path is not None:
                return structured_text(path, detail)
            with tempfile.NamedTemporaryFile(prefix="intel-npu-panel-", suffix=".png") as image:
                return structured_text(capture_current_monitor(Path(image.name)), detail)

        def done(result):
            stats = result["stats"]
            for badge, (text, tone) in zip(
                self.screen_badges,
                [
                    (f"{stats['lines']} lines · {stats['words']} words", "neutral"),
                    (f"~{stats['estimated_tokens']:,} tokens", "ok"),
                    (f"~{stats['estimated_image_tokens_avoided']:,} as an image", "neutral"),
                ],
            ):
                badge.set(text, tone)
                badge.show()
            body = result.get("text") or "\n".join(
                f"{line['bbox']}  conf={line['conf']:3d}  {line['text']}" for line in result["lines"]
            )
            warnings = "\n".join(result["warnings"])
            self.screen_out.setPlainText(body + (f"\n\n{warnings}" if warnings else ""))

        self._run("Reading the screen", work, done)

    # ---------------------------------------------------------------- search

    def _search_page(self) -> QWidget:
        page = Page(
            "Search",
            "Search your own files by meaning. Embeddings are computed on the NPU and stay on this machine.",
        )
        page.header.add_action(button("Filter a file…", self.filter_file,
                                      tip="Keep only the parts of one large file that match the query"))
        page.header.add_action(button("Index a folder…", self.index_folder))

        self.query = QLineEdit()
        self.query.setObjectName("searchField")
        self.query.setPlaceholderText("What are you looking for?")
        self.query.returnPressed.connect(self.search)
        self.rerank = QCheckBox("Rerank")
        if RERANK_MODEL.is_dir():
            self.rerank.setToolTip("Re-score the top passages with a cross-encoder. Slower, often better.")
        else:
            self.rerank.setEnabled(False)
            self.rerank.setToolTip("Not installed. Run scripts/download-models.py --with-reranker.")
        page.add(row(self.query, self.rerank, button("Search", self.search, primary=True), stretch_at=0))

        self.index_summary = label("", "hint", wrap=True)
        page.add(self.index_summary)

        self.search_out = QTextBrowser()
        self.search_out.setOpenLinks(False)
        self.search_out.anchorClicked.connect(self._open_hit)
        self.search_out.setPlaceholderText("Results appear here.")
        page.add(self.search_out, 1)
        self._refresh_index_summary()
        return page

    def _refresh_index_summary(self):
        if not SEMANTIC_DB.exists():
            self.index_summary.setText("Nothing indexed yet. Choose Index a folder to start.")
            return
        try:
            from .semantic import SemanticIndex

            status = SemanticIndex().status()
        except Exception:
            return
        roots = ", ".join(Path(root).name or root for root in status["roots"][:4])
        more = f" and {len(status['roots']) - 4} more" if len(status["roots"]) > 4 else ""
        self.index_summary.setText(
            f"{status['files']:,} files and {status['chunks']:,} passages indexed from {roots}{more}."
        )

    def _palette_html(self) -> dict:
        p = theme.current()
        return {"muted": p.muted, "accent": p.accent, "border": p.border, "raised": p.raised, "text": p.text}

    @staticmethod
    def _href(path: Path) -> str:
        """A link that survives spaces and quotes in the file name."""
        encoded = QUrl.fromLocalFile(str(path)).toEncoded(QUrl.ComponentFormattingOption.FullyEncoded)
        return html.escape(bytes(encoded).decode("ascii").replace("'", "%27"), quote=True)

    def _open_hit(self, url: QUrl):
        QDesktopServices.openUrl(url)

    def index_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, "Choose a folder to index")
        if not chosen:
            return

        def work():
            from .semantic import SemanticIndex

            return SemanticIndex().index(chosen)

        def done(result):
            c = self._palette_html()
            parts = [
                f"<h3>Indexed {html.escape(Path(chosen).name)}</h3>",
                f"<p>{result['files_seen']:,} files seen · {result['files_updated']:,} updated · "
                f"{result['files_unchanged']:,} unchanged · {result['files_removed']:,} removed · "
                f"{result['chunks_added']:,} passages added</p>",
            ]
            if result.get("documents_enabled"):
                parts.append(f"<p>{result.get('documents_read', 0):,} documents converted with LiteParse.</p>")
            for key in ("rebuilt", "warning"):
                if result.get(key):
                    parts.append(f"<p style='color:{c['muted']}'>{html.escape(result[key])}</p>")
            failures = result.get("document_failures") or []
            if failures:
                parts.append("<p><b>Could not convert:</b></p><ul>")
                parts += [f"<li>{html.escape(item)}</li>" for item in failures]
                parts.append("</ul>")
            self.search_out.setHtml("".join(parts))
            self._refresh_index_summary()

        self._run(f"Indexing {Path(chosen).name}", work, done)

    def search(self):
        query = self.query.text().strip()
        if not query:
            self.query.setFocus()
            return
        rerank = self.rerank.isChecked()

        def work():
            from .semantic import SemanticIndex

            return SemanticIndex().search(query, 8, None, rerank or None)

        self._run("Searching on the NPU", work, self._show_hits)

    def _show_hits(self, hits: list[dict]):
        self._last_hits = hits
        c = self._palette_html()
        if not hits:
            self.search_out.setHtml(
                f"<p style='color:{c['muted']}'>No matches. Index a folder first, or try other words.</p>"
            )
            return
        blocks = []
        for hit in hits:
            path = Path(hit["path"])
            score = f"{hit['score']:.2f}"
            if "rerank_score" in hit:
                score += f" · rerank {hit['rerank_score']:+.2f}"
            snippet = html.escape(hit["text"].strip()[:500]).replace("\n", "<br>")
            blocks.append(
                f"<table width='100%' cellpadding='12' cellspacing='0' border='0' "
                f"style='margin-bottom:10px; background:{c['raised']}'><tr><td>"
                f"<a href='{self._href(path)}' "
                f"style='color:{c['accent']}; font-weight:600; text-decoration:none'>{html.escape(path.name)}</a>"
                f"&nbsp;&nbsp;<span style='color:{c['muted']}'>lines {hit['start_line']}–{hit['end_line']} · "
                f"score {score}</span><br>"
                f"<span style='color:{c['muted']}; font-size:9pt'>{html.escape(str(path.parent))}</span>"
                f"<p style='margin-top:6px'>{snippet}</p></td></tr></table>"
            )
        self.search_out.setHtml("".join(blocks))

    def filter_file(self):
        query = self.query.text().strip()
        if not query:
            self.tasks.on_error("A question is needed", "Type what you are looking for in the search box first.")
            self.query.setFocus()
            return
        chosen, _ = QFileDialog.getOpenFileName(self, "Choose a large text file to filter")
        if not chosen:
            return

        def work():
            from .context_filter import filter_context

            return filter_context(chosen, query)

        def done(result):
            c = self._palette_html()
            head = (
                f"<h3>{html.escape(Path(chosen).name)}</h3><p>{result['input']['lines']:,} lines in, "
                f"{result['returned']['lines']:,} out · {result['returned']['reduction']} fewer tokens "
                f"(~{result['input']['estimated_tokens']:,} → ~{result['returned']['estimated_tokens']:,})</p>"
                f"<p style='color:{c['muted']}'>{html.escape(result['dropped']['note'])}</p>"
            )
            spans = "".join(
                f"<p style='color:{c['muted']}'>lines {span['start_line']}–{span['end_line']} · "
                f"score {span['score']:.3f}</p><pre>{html.escape(span['text'])}</pre>"
                for span in result["spans"]
            )
            self.search_out.setHtml(head + spans)

        self._run(f"Filtering {Path(chosen).name}", work, done)

    # -------------------------------------------------------------- settings

    def _settings_page(self) -> QWidget:
        page = Page("Settings", "Changes apply to applications started afterwards, not to models already loaded.")

        appearance = Card("Appearance", "System follows the desktop's light or dark preference.")
        self.theme_choice = QComboBox()
        self.theme_choice.addItems([name.capitalize() for name in theme.THEMES])
        self.theme_choice.setCurrentText(theme.preference().capitalize())
        self.theme_choice.setMinimumWidth(180)
        self.theme_choice.currentTextChanged.connect(self.save_theme)
        appearance.add(row(self.theme_choice, None))
        page.add(appearance)

        speech = Card("Speech model", "Larger Whisper models are more accurate and slower.")
        self.whisper_choice = QComboBox()
        self.whisper_choice.addItems(_model_choices())
        self.whisper_choice.setCurrentText(WHISPER_MODEL.name)
        self.whisper_choice.setMinimumWidth(280)
        speech.add(row(self.whisper_choice, button("Save", self.save_whisper, primary=True), None))
        self.whisper_note = label("", "hint", wrap=True)
        self.whisper_note.hide()
        speech.add(self.whisper_note)
        page.add(speech)

        options = Card("Runtime options")
        self.cache_box = QCheckBox("Cache compiled models on disk")
        self.cache_box.setChecked(config.flag("model_cache"))
        self.cache_box.toggled.connect(lambda value: self.save_flag("model_cache", value))
        options.add(self.cache_box)
        options.add(label(
            "Saves about 0.1 s of load time for roughly 1.2 GB, because the driver already caches the same "
            "graphs. Worth it only to avoid an occasional cold recompile.", "hint", wrap=True))
        self.turbo_box = QCheckBox("NPU turbo")
        self.turbo_box.setChecked(config.flag("turbo"))
        self.turbo_box.toggled.connect(lambda value: self.save_flag("turbo", value))
        options.add(self.turbo_box)
        options.add(label("Measured no effect on these models (241.2 ms against 240.1 ms). Raises power draw.",
                          "hint", wrap=True))
        page.add(options)

        self.override_note = label("", "warning", wrap=True)
        page.add(self.override_note)
        page.add(label(f"Settings file: {config.settings_path()}", "hint", selectable=True))
        page.layout_.addStretch(1)
        self._refresh_overrides()
        return page

    def save_whisper(self):
        config.update("whisper_model", self.whisper_choice.currentText())
        self.whisper_note.setText(
            f"Saved. New transcriptions use {self.whisper_choice.currentText()} once an application is restarted."
        )
        self.whisper_note.show()
        self.model_badge.set(f"model  {self.whisper_choice.currentText()}", "neutral")
        self._refresh_overrides()

    def save_theme(self, choice: str):
        config.update("theme", choice.lower())
        theme.restyle_app(QApplication.instance())
        # Result cards are HTML with colours baked in, so redraw them.
        if getattr(self, "_last_hits", None) is not None:
            self._show_hits(self._last_hits)
        self.set_status(f"Appearance: {choice}")
        self._refresh_overrides()

    def save_flag(self, name: str, value: bool):
        config.update(name, bool(value))
        self.set_status(f"Saved {name} = {bool(value)}")
        self._refresh_overrides()

    def _refresh_overrides(self):
        masked = [
            f"{name} (set by {config.overridden(name)})"
            for name in ("whisper_model", "model_cache", "turbo", "theme")
            if config.overridden(name)
        ]
        self.override_note.setText(
            "These settings are overridden by environment variables, so changes here will not take effect "
            "until the variables are unset: " + ", ".join(masked)
            if masked
            else ""
        )
        self.override_note.setVisible(bool(masked))

    # ----------------------------------------------------------------- close

    def closeEvent(self, event):
        self.recorder.abort()
        super().closeEvent(event)


def application() -> QApplication:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Intel NPU Tools")
    app.setDesktopFileName("intel-npu-panel")
    theme.apply(app)
    return app


def main():
    app = application()
    window = Panel()
    window.show()
    sys.exit(app.exec())
