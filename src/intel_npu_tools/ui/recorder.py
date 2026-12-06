"""Microphone capture through PipeWire, shared by the panel and the speech app.

pw-record writes a 16 kHz mono WAV, which is what Whisper wants, so nothing has
to be resampled afterwards. It runs in its own process group so SIGINT reaches
it alone and it finishes the WAV header before exiting; killing it outright
leaves a file the decoder rejects.
"""

from __future__ import annotations

import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path


class Recorder:
    def __init__(self, prefix: str = "intel-npu-"):
        self.prefix = prefix
        self.process: subprocess.Popen | None = None
        self.path: str | None = None
        self.started_at = 0.0

    @property
    def active(self) -> bool:
        return self.process is not None

    @property
    def elapsed(self) -> float:
        return time.monotonic() - self.started_at if self.active else 0.0

    def start(self) -> None:
        handle = tempfile.NamedTemporaryFile(prefix=self.prefix, suffix=".wav", delete=False)
        handle.close()
        self.path = handle.name
        self.process = subprocess.Popen(
            ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", self.path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.started_at = time.monotonic()

    def stop(self) -> str | None:
        """Finish the recording and return the WAV path (the caller discards it)."""
        process, self.process = self.process, None
        if process is None:
            return None
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=5)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            process.kill()
        return self.path

    def abort(self) -> None:
        """Stop without keeping anything, for closing a window mid-recording."""
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            self.process = None
        self.discard()

    def discard(self) -> None:
        if not self.path:
            return
        try:
            os.unlink(self.path)
        except OSError:
            pass
        self.path = None


def format_elapsed(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60}:{seconds % 60:02d}"


def exists(path: str | None) -> bool:
    return bool(path) and Path(path).exists()
