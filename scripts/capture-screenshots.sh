#!/bin/bash
# Capture the application screenshots used in the README.
#
# Renders each window with Qt's offscreen platform rather than on screen, so
# regenerating the images never steals focus from whoever is running it and the
# result does not depend on their wallpaper, panel or window decorations. The
# images are therefore reproducible, which is the point: a screenshot that
# nobody can regenerate goes stale the first time the interface changes.
#
# Usage: capture-screenshots.sh [output-dir]
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUTPUT="${1:-$PROJECT_DIR/docs/images}"
DATA_DIR="${INTEL_NPU_TOOLS_HOME:-}"
if [ -z "$DATA_DIR" ]; then
  # An installation predating the rename keeps its virtual environment under
  # the old directory name; use whichever is actually there, as the installer
  # and the runtime do.
  DATA_DIR="$HOME/.local/share/intel-npu-tools"
  if [ ! -e "$DATA_DIR" ] && [ -e "$HOME/.local/share/intel-arrow-lake-npu-tools" ]; then
    DATA_DIR="$HOME/.local/share/intel-arrow-lake-npu-tools"
  fi
fi
VENV="$DATA_DIR/venv"
PYTHON="${PYTHON:-$VENV/bin/python}"
[[ -x "$PYTHON" ]] || { echo "No Python at $PYTHON; run install.sh first or set PYTHON." >&2; exit 1; }

# The NPU needs the render group, and the overview queries the device.
if ! id -nG | tr ' ' '\n' | grep -qx render; then
  echo "Not in the render group; the overview will show no NPU." >&2
fi

mkdir -p "$OUTPUT"
# Everything shown comes from a throwaway data directory, not the user's own:
# the search index is this repository's documentation, the voice clip is
# synthesised, and the screen text is a rendered page of the README. So the
# images show real NPU output without exposing anyone's files or paths. Only the
# models are borrowed, by symlink, from the real installation.
SANDBOX="$(mktemp -d /tmp/intel-npu-screenshots-XXXXXX)"
trap 'rm -rf "$SANDBOX"' EXIT
ln -s "$DATA_DIR/models" "$SANDBOX/models"
# Copied, not indexed in place, so result cards show sandbox paths rather than
# wherever the checkout happens to live.
mkdir -p "$SANDBOX/project"
cp -r "$PROJECT_DIR/docs" "$PROJECT_DIR/README.md" "$SANDBOX/project/"
rm -rf "$SANDBOX/project/docs/images"
if command -v espeak-ng >/dev/null; then
  espeak-ng -v en-us -s 150 -w "$SANDBOX/dictation.wav" \
    "Remind me to renew the domain on Friday, and move the team meeting to ten thirty."
fi

# Qt renders offscreen, so no display, compositor or wallpaper is involved.
for theme in dark light; do
  QT_QPA_PLATFORM=offscreen INTEL_NPU_TOOLS_HOME="$SANDBOX" INTEL_NPU_TOOLS_THEME="$theme" \
    PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON" - "$OUTPUT" "$PROJECT_DIR" "$SANDBOX" "$theme" <<'PY'
import sys
import time
from pathlib import Path

output, project, sandbox, theme_name = sys.argv[1:5]
suffix = "" if theme_name == "dark" else "-light"

from PySide6.QtGui import (  # noqa: E402
    QAbstractTextDocumentLayout, QColor, QFont, QImage, QPainter, QPalette, QTextDocument,
)

from intel_npu_tools import ocr_app, panel, speech_app  # noqa: E402
from intel_npu_tools.semantic import SemanticIndex  # noqa: E402

app = panel.application()


def settle(window, seconds=0.4, limit=120):
    end = time.monotonic() + seconds
    deadline = time.monotonic() + limit
    while time.monotonic() < end or (window is not None and window.tasks.running and time.monotonic() < deadline):
        app.processEvents()
        time.sleep(0.02)


def save(widget, name):
    widget.grab().save(f"{output}/{name}{suffix}.png")
    print(f"  {name}{suffix}.png")


# The index: this project's own documentation, embedded on the NPU.
if not (Path(sandbox) / "semantic-index.sqlite3").exists():
    SemanticIndex().index(str(Path(sandbox) / "project"))

# A page of text to read back, rendered rather than borrowed from a screen.
page = Path(sandbox) / "page.png"
if not page.exists():
    document = QTextDocument()
    document.setDefaultFont(QFont("DejaVu Sans", 15))
    document.setTextWidth(900)
    document.setMarkdown((Path(project) / "docs" / "SEMANTIC_SEARCH.md").read_text(encoding="utf-8")[:900])
    image = QImage(940, int(document.size().height()) + 40, QImage.Format.Format_RGB32)
    image.fill(0xFFFFFF)
    painter = QPainter(image)
    painter.translate(20, 20)
    # Black on white whatever the theme: the page stands in for a screen, and
    # Markdown text takes its colour from the paint context's palette.
    context = QAbstractTextDocumentLayout.PaintContext()
    context.palette.setColor(QPalette.ColorRole.Text, QColor("#111111"))
    document.documentLayout().draw(painter, context)
    painter.end()
    image.save(str(page))

window = panel.Panel()
window.resize(1060, 720)
window.show()
settle(window)

for index, name in enumerate(panel.SECTIONS):
    window.nav.setCurrentRow(index)
    if name == "Voice" and (Path(sandbox) / "dictation.wav").exists():
        from intel_npu_tools.audio import transcribe_file

        window._run("Transcribing dictation.wav", lambda: transcribe_file(Path(sandbox) / "dictation.wav"),
                    window.voice_out.setPlainText)
    if name == "Screen":
        window.read_screen(page)
    if name == "Search":
        window.query.setText("How do I make scanned PDFs searchable?")
        window.search()
    settle(window, 0.6)
    save(window, f"panel-{name.lower()}")

speech = speech_app.SpeechApp(load_model=False)
speech.ready()
speech.text.setPlainText(window.voice_out.toPlainText())
speech.state.set("Copied", "ok")
speech.show()
settle(None)
save(speech, "speech")

from intel_npu_tools.ocr import extract_text  # noqa: E402

result = extract_text(page)
ocr = ocr_app.ResultWindow(result, page, "wl-copy")
ocr.show()
settle(None)
save(ocr, "ocr")
PY
done
