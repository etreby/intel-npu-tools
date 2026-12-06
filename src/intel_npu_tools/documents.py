"""Turn PDFs, Office files and images into Markdown so semantic search can read them.

The conversion is done by LiteParse, which is an optional dependency. When it is
installed and its `ocria-nano` model package has been pulled, scanned pages and
images are read by OCRia-nano-1 on the CPU; without the model package LiteParse
falls back to Tesseract. Born-digital PDFs use their own text layer either way.

Nothing here runs on the NPU. The OCR models are a few million parameters, and
at that size the NPU's per-inference overhead makes the CPU faster. The NPU is
still used for what follows: embedding the extracted text.

If LiteParse is not importable, `default_reader()` returns None and documents
are simply not indexed; plain-text indexing is unaffected.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

DOCUMENT_SUFFIXES = {
    ".pdf", ".docx", ".xlsx", ".pptx",
    ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp",
}
# Scanned PDFs are large for the text they carry, so the cap is far above the
# 2 MiB applied to text files. The page cap bounds the time one file can take.
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
MAX_DOCUMENT_PAGES = 300

DocumentReader = Callable[[Path], str]


class LiteParseReader:
    """Callable that returns a document's Markdown, or raises on failure."""

    def __init__(self):
        import liteparse  # noqa: F401  (fail early if missing)

        self._parser = None
        self._lock = threading.Lock()

    def _get(self):
        if self._parser is None:
            import liteparse

            self._parser = liteparse.LiteParse(
                output_format="markdown",
                image_mode="off",
                extract_links=False,
                quiet=True,
                max_pages=MAX_DOCUMENT_PAGES,
                continue_on_page_error=True,
            )
        return self._parser

    def __call__(self, path: Path) -> str:
        with self._lock:
            return self._get().parse(str(path)).text or ""


def default_reader() -> DocumentReader | None:
    try:
        return LiteParseReader()
    except ImportError:
        return None


def ocr_backend() -> str:
    """Which OCR engine LiteParse will use, for status output."""
    try:
        import liteparse  # noqa: F401
    except ImportError:
        return "unavailable (pip install liteparse)"
    model = Path.home() / ".cache" / "liteparse" / "models" / "ocria-nano"
    if model.is_dir():
        return "ocria-nano"
    return "tesseract (run `lit models pull ocria-nano` for OCRia-nano-1)"
