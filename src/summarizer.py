"""Extractive summarization using sentence-level TF-IDF."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def split_sentences(text: str) -> list[str]:
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if len(part.strip()) > 25]


def extractive_summary(text: str, max_sentences: int = 5) -> list[str]:
    """Return the most representative original sentences in source order."""
    sentences = split_sentences(text)
    if len(sentences) <= max_sentences:
        return sentences
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform(sentences)
        centroid = matrix.mean(axis=0)
        scores = cosine_similarity(matrix, centroid).ravel()
    except ValueError:
        return sentences[:max_sentences]
    selected = sorted(scores.argsort()[-max_sentences:])
    return [sentences[int(index)] for index in selected]
