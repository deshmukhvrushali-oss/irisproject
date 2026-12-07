"""Document loading utilities for PDF and plain-text files."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import fitz


@dataclass(frozen=True)
class PageText:
    source: str
    page: int
    text: str


def load_document(file_name: str, file_bytes: bytes) -> list[PageText]:
    """Extract text while preserving page numbers (1-based).

    PDF files are read with PyMuPDF. TXT files are treated as one page.
    Empty pages are skipped. Unsupported formats raise ValueError.
    """
    suffix = Path(file_name).suffix.lower()
    if suffix == ".pdf":
        pages: list[PageText] = []
        try:
            with fitz.open(stream=BytesIO(file_bytes), filetype="pdf") as pdf:
                for index, page in enumerate(pdf, start=1):
                    text = page.get_text("text").strip()
                    if text:
                        pages.append(PageText(file_name, index, text))
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{file_name}': {exc}") from exc
        return pages

    if suffix == ".txt":
        try:
            text = file_bytes.decode("utf-8-sig").strip()
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1").strip()
        return [PageText(file_name, 1, text)] if text else []

    raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")
