"""Cover the control panel and the two quick-launch windows.

The widgets run on Qt's offscreen platform, so these tests need no display and
behave the same on a desktop, a virtual display and a CI runner. What they
protect: the model picker never offers a model that is not installed, the
sections are all there, settings reach the settings file, an environment
override is shown rather than silently winning, and the worker plumbing
delivers results and failures on the GUI thread and always re-enables controls.
"""

import os
import threading
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from intel_npu_tools import config, ocr_app, panel, speech_app  # noqa: E402
from intel_npu_tools.ui import theme  # noqa: E402
from intel_npu_tools.ui.tasks import TaskRunner  # noqa: E402


@pytest.fixture(scope="session")
def app():
    instance = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    theme.apply(instance)
    return instance


@pytest.fixture
def errors():
    return []


@pytest.fixture
def window(app, errors, monkeypatch):
    # The overview asks OpenVINO about the hardware when it opens; that is
    # slow and machine-specific, so it is skipped here.
    monkeypatch.setattr(panel.Panel, "refresh_overview", lambda self: None)
    created = panel.Panel(on_error=lambda title, message: errors.append((title, message)))
    yield created
    created.close()
    created.deleteLater()


def pump(app, ready, timeout=8.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if ready():
            return True
        time.sleep(0.01)
    return False


def test_model_choices_lists_only_installed_models(monkeypatch, tmp_path):
    """Offering a model that is not on disk produces a confusing failure later."""
    models = tmp_path / "models"
    (models / "whisper-base-int8-ov").mkdir(parents=True)
    (models / "whisper-small-int8-ov").mkdir()
    (models / "Qwen3-Embedding-0.6B-int8-ov").mkdir()
    (models / "not-a-directory.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(panel, "MODEL_DIR", models)
    assert panel._model_choices() == ["whisper-base-int8-ov", "whisper-small-int8-ov"]


def test_model_choices_falls_back_when_nothing_is_installed(monkeypatch, tmp_path):
    """An empty picker would leave the user unable to pick anything at all."""
    monkeypatch.setattr(panel, "MODEL_DIR", tmp_path / "absent")
    assert panel._model_choices() == [panel.DEFAULT_WHISPER_MODEL]


def test_every_section_is_present(window):
    names = [window.nav.item(index).text() for index in range(window.nav.count())]
    assert names == ["Overview", "Voice", "Screen", "Search", "Settings"]
    assert window.pages.count() == len(names)
    window.nav.setCurrentRow(3)
    assert window.pages.currentIndex() == 3


def test_saving_a_setting_writes_it_to_the_settings_file(window):
    window.whisper_choice.addItem("whisper-small-int8-ov")
    window.whisper_choice.setCurrentText("whisper-small-int8-ov")
    window.save_whisper()
    assert config.load()["whisper_model"] == "whisper-small-int8-ov"
    window.cache_box.setChecked(True)
    assert config.load()["model_cache"] is True


def test_the_appearance_choice_is_saved_and_applied(window, app):
    window.theme_choice.setCurrentText("Light")
    assert config.load()["theme"] == "light"
    assert theme.current() is theme.LIGHT
    assert theme.LIGHT.window in app.styleSheet()
    window.theme_choice.setCurrentText("Dark")
    assert theme.current() is theme.DARK


def test_an_overriding_variable_is_reported_to_the_user(monkeypatch, window):
    """A toggle that silently does nothing is the worst possible control."""
    monkeypatch.setenv("INTEL_NPU_TOOLS_TURBO", "1")
    window._refresh_overrides()
    assert "INTEL_NPU_TOOLS_TURBO" in window.override_note.text()
    assert not window.override_note.isHidden()


def test_a_failing_worker_reaches_the_user_instead_of_vanishing(app, window, errors):
    """An exception on a worker thread would otherwise be lost silently."""

    def explode():
        raise RuntimeError("the NPU said no")

    window._run("Doing a thing", explode)
    assert pump(app, lambda: bool(errors)), "the failure never reached the user"
    assert "the NPU said no" in errors[0][1]
    assert "failed" in window.status()


def test_a_successful_worker_reports_its_duration(app, window):
    received: list = []
    window._run("Counting", lambda: 41 + 1, received.append)
    assert pump(app, lambda: bool(received)), "the result never arrived"
    assert received == [42]
    assert "done in" in window.status()
    assert window.busy.isHidden()


def test_widget_updates_happen_on_the_main_thread(app, window):
    """Qt widgets are not thread-safe; a worker touching one crashes at random."""
    main = threading.get_ident()
    seen: list = []
    worker_thread: list = []

    def work():
        worker_thread.append(threading.get_ident())

    window._run("Checking threads", work, lambda _: seen.append(threading.get_ident()))
    assert pump(app, lambda: bool(seen)), "the callback never ran"
    assert worker_thread[0] != main, "the work itself must not run on the main thread"
    assert seen[0] == main, "the result must be delivered on the main thread"


def test_a_failed_transcription_re_enables_the_record_button(app, window):
    """One transient failure used to disable recording for the window's lifetime."""
    window.record_button.setEnabled(False)

    def explode():
        raise RuntimeError("no microphone")

    window._run("Transcribing", explode, always=lambda: window.record_button.setEnabled(True))
    assert pump(app, lambda: window.record_button.isEnabled()), "the always callback never ran"


def test_always_runs_even_when_the_result_handler_raises(app, errors):
    """A bug in a done callback must not strand the window in a disabled state."""
    runner = TaskRunner(on_error=lambda title, message: errors.append(message))
    cleaned: list = []

    def broken(_result):
        raise ValueError("bad handler")

    runner.run("Working", lambda: 1, broken, lambda: cleaned.append(True))
    assert pump(app, lambda: bool(cleaned)), "cleanup was skipped when done raised"
    assert errors and "bad handler" in errors[0]


def test_search_results_link_to_their_files(window):
    window._show_hits(
        [{"path": "/tmp/a report's.pdf", "score": 0.5, "start_line": 1, "end_line": 3, "text": "hello <b>"}]
    )
    html = window.search_out.toHtml()
    assert "report" in html
    assert "file:///tmp/a%20report%27s.pdf" in html
    assert "&lt;b&gt;" in html, "snippets must be escaped, not rendered as markup"


def test_the_speech_app_enables_recording_only_once_ready(app):
    window = speech_app.SpeechApp(on_error=lambda *_: None, load_model=False)
    try:
        assert not window.record_button.isEnabled()
        window.ready()
        assert window.record_button.isEnabled()
        assert window.state.text() == "Ready"
    finally:
        window.close()


def test_the_ocr_window_shows_the_text_and_its_copy_state(app):
    window = ocr_app.ResultWindow({"text": "Parts list", "npu_regions": 3}, None, "wl-copy")
    try:
        assert window.text.toPlainText() == "Parts list"
        assert window.state.text() == "Copied to clipboard"
    finally:
        window.close()


@pytest.mark.parametrize("portal, scheme, expected", [
    (1, "light", "dark"),   # the portal wins over Qt, which misreports KDE as light
    (2, "dark", "light"),
    (0, "light", "light"),  # no portal preference: fall back to Qt
    (0, "dark", "dark"),
])
def test_system_appearance_follows_the_desktop_portal(app, monkeypatch, portal, scheme, expected):
    from PySide6.QtCore import Qt

    config.update("theme", "system")
    monkeypatch.setattr(theme, "_portal_scheme", lambda: portal)
    monkeypatch.setattr(
        app.styleHints(), "colorScheme",
        lambda: Qt.ColorScheme.Light if scheme == "light" else Qt.ColorScheme.Dark,
        raising=False,
    )
    assert theme.current().name == expected
