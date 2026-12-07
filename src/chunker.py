"""Page-aware text chunking."""
from dataclasses import dataclass

from src.document_loader import PageText


@dataclass(frozen=True)
class TextChunk:
    source: str
    page: int
    text: str


def split_into_chunks(pages: list[PageText], chunk_size: int = 1000, overlap: int = 160) -> list[TextChunk]:
    """Split page text into overlapping chunks without losing source metadata."""
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks: list[TextChunk] = []
    step = chunk_size - overlap
    for page in pages:
        text = " ".join(page.text.split())
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()
            if piece:
                chunks.append(TextChunk(page.source, page.page, piece))
            if end == len(text):
                break
            start += step
    return chunks
