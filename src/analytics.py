"""Lightweight document-level statistics and comparison helpers."""
from collections import Counter
import re

STOP_WORDS = {
    "about", "after", "again", "against", "also", "among", "because", "been",
    "before", "being", "between", "both", "could", "does", "during", "each",
    "from", "have", "into", "more", "most", "other", "over", "same", "should",
    "some", "such", "than", "that", "their", "them", "there", "these", "they",
    "this", "those", "through", "under", "very", "were", "what", "when", "where",
    "which", "while", "with", "would", "your", "using", "used", "within",
}


def top_terms(text: str, limit: int = 8) -> list[tuple[str, int]]:
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{2,}", text.lower())
    counts = Counter(word for word in words if word not in STOP_WORDS)
    return counts.most_common(limit)


def document_stats(pages: list) -> dict[str, int]:
    text = " ".join(page.text for page in pages)
    return {
        "pages_with_text": len(pages),
        "words": len(re.findall(r"\b\w+\b", text)),
        "characters": len(text),
    }
