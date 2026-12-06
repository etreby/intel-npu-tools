"""Shared Qt pieces for the control panel and the two quick-launch apps.

Everything visual lives here so the three windows look like one product:
`theme` holds the palette and stylesheet, `tasks` runs NPU work off the GUI
thread, `recorder` owns the microphone subprocess, and `widgets` holds the
small composites (cards, tiles, badges) the pages are built from.

Qt is the optional `gui` extra, so importing this package without it exits with
an instruction rather than a traceback.
"""

try:
    import PySide6  # noqa: F401
except ImportError as error:  # pragma: no cover - exercised only without Qt
    raise SystemExit(
        "The Intel NPU desktop windows need Qt for Python, which is not installed.\n"
        "Install it with:  pip install 'intel-npu-tools[gui]'\n"
        "(the MCP server and command-line tools work without it)."
    ) from error
