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
# Qt renders offscreen, so no display, compositor or wallpaper is involved and
# the images come out identical on any machine. The theme is pinned to dark so
# the README does not change with whoever regenerated it.
QT_QPA_PLATFORM=offscreen INTEL_NPU_TOOLS_THEME="${THEME:-dark}" \
  PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" - "$OUTPUT" <<'PY'
import sys
import time

from intel_npu_tools import panel, speech_app

output = sys.argv[1]
app = panel.application()


def settle(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.02)


window = panel.Panel()
window.resize(1060, 720)
window.show()
settle(1)
deadline = time.monotonic() + 30
while window.tasks.running and time.monotonic() < deadline:
    settle(0.2)
for index, name in enumerate(panel.SECTIONS):
    window.nav.setCurrentRow(index)
    settle(0.4)
    window.grab().save(f"{output}/panel-{name.lower()}.png")
    print(f"  panel-{name.lower()}.png")

speech = speech_app.SpeechApp(load_model=False)
speech.ready()
speech.show()
settle(0.4)
speech.grab().save(f"{output}/speech.png")
print("  speech.png")
PY
