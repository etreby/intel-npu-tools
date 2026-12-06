"""Palette and stylesheet, following the desktop's light or dark preference.

The pip build of Qt cannot load the desktop's own platform theme (KDE's or
GNOME's), so the windows would otherwise get Qt's plain Fusion look. Instead the
app draws its own consistent style and only takes the light/dark choice from the
desktop. That choice is read from the XDG desktop portal directly: the pip build
of Qt does not consult the portal on KDE and reports Light on a dark Plasma
desktop. Qt's own colorScheme() is only the fallback when no portal answers.
It re-applies itself when the preference changes while a window is open.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import SLOT, QObject, Qt, Slot
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Palette:
    name: str
    window: str
    sidebar: str
    surface: str
    raised: str
    border: str
    text: str
    muted: str
    accent: str
    accent_text: str
    accent_soft: str
    success: str
    warning: str
    danger: str


DARK = Palette(
    name="dark",
    window="#111318",
    sidebar="#0c0e12",
    surface="#191c23",
    raised="#21252e",
    border="#2a2f3a",
    text="#e8ecf3",
    muted="#8b94a5",
    accent="#4f8cff",
    accent_text="#ffffff",
    accent_soft="#1c2a45",
    success="#3fb27f",
    warning="#e2a23b",
    danger="#ef5d5d",
)

LIGHT = Palette(
    name="light",
    window="#f4f5f8",
    sidebar="#eceef3",
    surface="#ffffff",
    raised="#f7f8fa",
    border="#dfe2e8",
    text="#1a1e27",
    muted="#646c7a",
    accent="#2f6fe8",
    accent_text="#ffffff",
    accent_soft="#e3ecfd",
    success="#22915f",
    warning="#b97a12",
    danger="#d23c3c",
)


THEMES = ("system", "light", "dark")


def preference() -> str:
    """The saved Appearance choice: system, light or dark."""
    from .. import config

    choice = config.text("theme", "system").lower()
    return choice if choice in THEMES else "system"


def current() -> Palette:
    choice = preference()
    if choice == "light":
        return LIGHT
    if choice == "dark":
        return DARK
    portal = _portal_scheme()
    if portal == 2:
        return LIGHT
    if portal == 1:
        return DARK
    app = QApplication.instance()
    if app is not None and app.styleHints().colorScheme() == Qt.ColorScheme.Light:
        return LIGHT
    return DARK


_PORTAL = ("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop", "org.freedesktop.portal.Settings")
_portal_cache: list[int] = []


def _portal_scheme() -> int:
    """org.freedesktop.appearance color-scheme: 0 no preference, 1 dark, 2 light."""
    if _portal_cache:
        return _portal_cache[0]
    value = 0
    try:
        from PySide6.QtDBus import QDBusConnection, QDBusInterface

        bus = QDBusConnection.sessionBus()
        if bus.isConnected():
            interface = QDBusInterface(*_PORTAL, bus)
            interface.setTimeout(500)
            arguments = interface.call("ReadOne", "org.freedesktop.appearance", "color-scheme").arguments()
            if arguments:
                raw = arguments[0]
                raw = raw.variant() if hasattr(raw, "variant") else raw
                value = int(raw) if isinstance(raw, int) else 0
    except Exception:
        value = 0
    _portal_cache.append(value)
    return value


class _PortalWatcher(QObject):
    """Restyles the app when the desktop switches between light and dark."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        self.app = app
        try:
            from PySide6.QtDBus import QDBusConnection

            QDBusConnection.sessionBus().connect(
                _PORTAL[0], _PORTAL[1], _PORTAL[2], "SettingChanged", self, SLOT("changed(QString,QString,QDBusVariant)")
            )
        except Exception:
            pass

    @Slot(str, str, "QDBusVariant")
    def changed(self, namespace, key, value):
        if namespace == "org.freedesktop.appearance" and key == "color-scheme":
            _portal_cache.clear()
            restyle_app(self.app)


def stylesheet(p: Palette) -> str:
    icons = _icons(p)
    return f"""
    QWidget {{ color: {p.text}; font-size: 10.5pt; }}
    QMainWindow, QDialog, #root {{ background: {p.window}; }}
    QToolTip {{ background: {p.raised}; color: {p.text}; border: 1px solid {p.border}; padding: 4px 6px; }}

    /* ---- sidebar navigation ---- */
    #sidebar {{ background: {p.sidebar}; border-right: 1px solid {p.border}; }}
    #brand {{ font-size: 12.5pt; font-weight: 700; }}
    #brandSub {{ color: {p.muted}; font-size: 9pt; }}
    #nav {{ background: transparent; border: none; outline: none; }}
    #nav::item {{ padding: 9px 12px; margin: 1px 0; border-radius: 8px; color: {p.muted}; }}
    #nav::item:hover {{ background: {p.raised}; color: {p.text}; }}
    #nav::item:selected {{ background: {p.accent_soft}; color: {p.text}; font-weight: 600; }}

    /* ---- page chrome ---- */
    #pageTitle {{ font-size: 18pt; font-weight: 700; }}
    #pageSubtitle {{ color: {p.muted}; }}
    #sectionTitle {{ font-size: 11pt; font-weight: 650; }}
    #muted, QLabel[muted="true"] {{ color: {p.muted}; }}
    #hint {{ color: {p.muted}; font-size: 9.5pt; }}
    #warning {{ color: {p.warning}; }}

    #card {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; }}
    #tile {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: 12px; }}
    #tileLabel {{ color: {p.muted}; font-size: 9pt; text-transform: uppercase; letter-spacing: 0.5px; }}
    #tileValue {{ font-size: 15pt; font-weight: 700; }}
    #tileDetail {{ color: {p.muted}; font-size: 9pt; }}

    #badge {{ border-radius: 10px; padding: 2px 10px; font-size: 9pt; font-weight: 600; }}
    #badge[tone="ok"] {{ background: {_mix(p.success, p.surface)}; color: {p.success}; }}
    #badge[tone="warn"] {{ background: {_mix(p.warning, p.surface)}; color: {p.warning}; }}
    #badge[tone="bad"] {{ background: {_mix(p.danger, p.surface)}; color: {p.danger}; }}
    #badge[tone="busy"] {{ background: {p.accent_soft}; color: {p.accent}; }}
    #badge[tone="neutral"] {{ background: {p.raised}; color: {p.muted}; }}

    /* ---- controls ---- */
    QPushButton {{
        background: {p.raised}; border: 1px solid {p.border}; border-radius: 8px;
        padding: 7px 14px; font-weight: 550;
    }}
    QPushButton:hover {{ border-color: {p.accent}; }}
    QPushButton:pressed {{ background: {p.accent_soft}; }}
    QPushButton:disabled {{ color: {p.muted}; border-color: {p.border}; background: {p.surface}; }}
    QPushButton[primary="true"] {{ background: {p.accent}; color: {p.accent_text}; border-color: {p.accent}; }}
    QPushButton[primary="true"]:hover {{ background: {_lighten(p.accent)}; }}
    QPushButton[primary="true"]:disabled {{ background: {p.raised}; color: {p.muted}; border-color: {p.border}; }}
    QPushButton[danger="true"] {{ background: {p.danger}; color: #ffffff; border-color: {p.danger}; }}
    QPushButton#recordButton {{
        min-width: 88px; min-height: 88px; max-width: 88px; max-height: 88px;
        border-radius: 44px; font-size: 10pt; font-weight: 700; padding: 0;
    }}
    QPushButton#ghost {{ background: transparent; border-color: transparent; color: {p.muted}; }}
    QPushButton#ghost:hover {{ color: {p.text}; background: {p.raised}; }}

    QLineEdit, QComboBox, QPlainTextEdit, QTextBrowser, QTextEdit, QListWidget {{
        background: {p.surface}; border: 1px solid {p.border}; border-radius: 8px;
        selection-background-color: {p.accent}; selection-color: {p.accent_text};
    }}
    QLineEdit, QComboBox {{ padding: 7px 10px; }}
    QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QTextBrowser:focus {{ border-color: {p.accent}; }}
    QLineEdit#searchField {{ font-size: 12pt; padding: 10px 14px; border-radius: 10px; }}
    QPlainTextEdit, QTextBrowser {{ padding: 8px; }}
    QPlainTextEdit#transcript {{ font-size: 13pt; }}
    QPlainTextEdit#mono, QTextBrowser#mono {{ font-family: monospace; font-size: 9.5pt; }}
    QComboBox::drop-down {{ border: none; width: 22px; }}
    QComboBox QAbstractItemView {{
        background: {p.surface}; border: 1px solid {p.border};
        selection-background-color: {p.accent_soft}; selection-color: {p.text}; outline: none;
    }}

    QCheckBox {{ spacing: 10px; }}
    QCheckBox::indicator {{ width: 36px; height: 20px; }}
    QCheckBox::indicator:unchecked {{ image: url({icons['switch_off']}); }}
    QCheckBox::indicator:checked {{ image: url({icons['switch_on']}); }}
    QCheckBox::indicator:disabled {{ image: url({icons['switch_disabled']}); }}
    QComboBox::down-arrow {{ image: url({icons['chevron']}); width: 12px; height: 12px; }}

    QScrollArea {{ background: transparent; border: none; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {p.border}; border-radius: 4px; min-height: 30px; }}
    QScrollBar::handle:vertical:hover {{ background: {p.muted}; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
    QScrollBar:horizontal {{ height: 0; }}

    #statusBar {{ background: {p.sidebar}; border-top: 1px solid {p.border}; }}
    #statusText {{ color: {p.muted}; font-size: 9.5pt; }}
    QProgressBar {{ background: {p.raised}; border: none; border-radius: 2px; max-height: 4px; }}
    QProgressBar::chunk {{ background: {p.accent}; border-radius: 2px; }}
    """


def _icons(p: Palette) -> dict[str, str]:
    """Write the few vector images the stylesheet needs, once per palette.

    Qt stylesheets cannot draw a switch knob or a chevron, only reference an
    image, so these are generated from the palette rather than shipped as files
    that would have to be kept in step with the colours.
    """
    folder = Path(tempfile.gettempdir()) / f"intel-npu-tools-ui-{p.name}"
    folder.mkdir(exist_ok=True)

    def switch(track: str, knob: str, x: int) -> str:
        return (
            "<svg xmlns='http://www.w3.org/2000/svg' width='36' height='20' viewBox='0 0 36 20'>"
            f"<rect x='0.5' y='0.5' width='35' height='19' rx='9.5' fill='{track}' stroke='{p.border}'/>"
            f"<circle cx='{x}' cy='10' r='7' fill='{knob}'/></svg>"
        )

    images = {
        "switch_off": switch(p.raised, p.muted, 10),
        "switch_on": switch(p.accent, "#ffffff", 26),
        "switch_disabled": switch(p.surface, p.border, 10),
        "chevron": (
            "<svg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'>"
            f"<path d='M2.5 4.5 L6 8 L9.5 4.5' fill='none' stroke='{p.muted}' stroke-width='1.6' "
            "stroke-linecap='round' stroke-linejoin='round'/></svg>"
        ),
    }
    paths = {}
    for name, svg in images.items():
        path = folder / f"{name}.svg"
        if not path.exists() or path.read_text() != svg:
            path.write_text(svg)
        paths[name] = path.as_posix()
    return paths


def _mix(color: str, base: str, amount: float = 0.16) -> str:
    """`amount` of `color` over `base`, for tinted badge backgrounds."""
    a, b = QColor(color), QColor(base)
    r = round(a.red() * amount + b.red() * (1 - amount))
    g = round(a.green() * amount + b.green() * (1 - amount))
    bl = round(a.blue() * amount + b.blue() * (1 - amount))
    return QColor(r, g, bl).name()


def _lighten(color: str) -> str:
    return QColor(color).lighter(112).name()


def apply(app: QApplication) -> None:
    """Style the application now and again whenever the desktop flips light/dark."""
    app.setStyle("Fusion")
    font = QFont(app.font())
    if font.pointSizeF() < 10:
        font.setPointSizeF(10)
    app.setFont(font)

    def restyle(*_):
        restyle_app(app)

    restyle()
    app.styleHints().colorSchemeChanged.connect(restyle)
    app._intel_npu_portal_watcher = _PortalWatcher(app)


def restyle_app(app: QApplication) -> None:
    """Apply the current palette; called again when the preference changes."""
    palette = current()
    qp = QPalette()
    for role, value in (
        (QPalette.ColorRole.Window, palette.window),
        (QPalette.ColorRole.WindowText, palette.text),
        (QPalette.ColorRole.Base, palette.surface),
        (QPalette.ColorRole.AlternateBase, palette.raised),
        (QPalette.ColorRole.Text, palette.text),
        (QPalette.ColorRole.Button, palette.raised),
        (QPalette.ColorRole.ButtonText, palette.text),
        (QPalette.ColorRole.Highlight, palette.accent),
        (QPalette.ColorRole.HighlightedText, palette.accent_text),
        (QPalette.ColorRole.PlaceholderText, palette.muted),
        (QPalette.ColorRole.Link, palette.accent),
    ):
        qp.setColor(role, QColor(value))
    app.setPalette(qp)
    app.setStyleSheet(stylesheet(palette))


def repolish(widget) -> None:
    """Re-evaluate the stylesheet after a dynamic property (tone, primary) changes."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
    widget.update()
