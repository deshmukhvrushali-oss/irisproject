"""TF-IDF based evidence retrieval."""
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.chunker import TextChunk


@dataclass(frozen=True)
class SearchResult:
    chunk: TextChunk
    score: float


class TfidfRetriever:
    """Small in-memory retrieval index suitable for student-sized collections."""

    def __init__(self) -> None:
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._chunks: list[TextChunk] = []

    @property
    def is_ready(self) -> bool:
        return self._matrix is not None and bool(self._chunks)

    def fit(self, chunks: list[TextChunk]) -> None:
        usable = [chunk for chunk in chunks if chunk.text.strip()]
        if not usable:
            raise ValueError("No readable text chunks were found in the uploaded documents.")
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
            sublinear_tf=True,
        )
        try:
            self._matrix = self._vectorizer.fit_transform([item.text for item in usable])
        except ValueError as exc:
            raise ValueError("The documents do not contain enough searchable text.") from exc
        self._chunks = usable

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.is_ready or self._vectorizer is None:
            raise RuntimeError("Build the search index before searching.")
        if not query.strip():
            return []
        query_vector = self._vectorizer.transform([query.strip()])
        scores = cosine_similarity(query_vector, self._matrix).ravel()
        ranked = scores.argsort()[::-1][: max(1, top_k)]
        return [
            SearchResult(self._chunks[int(index)], float(scores[index]))
            for index in ranked
            if scores[index] > 0
        ]
