from src.analytics import document_stats, top_terms
from src.chunker import split_into_chunks
from src.document_loader import PageText
from src.retriever import TfidfRetriever
from src.summarizer import extractive_summary


def test_chunking_preserves_source_and_page():
    pages = [PageText("paper.pdf", 2, "research " * 180)]
    chunks = split_into_chunks(pages, chunk_size=300, overlap=50)
    assert len(chunks) > 1
    assert all(chunk.source == "paper.pdf" and chunk.page == 2 for chunk in chunks)


def test_retriever_finds_relevant_passage():
    chunks = [
        split_into_chunks([PageText("vision.pdf", 1, "Convolutional neural networks are widely used for image classification.")])[0],
        split_into_chunks([PageText("finance.txt", 1, "Financial markets include stocks, bonds and interest rates.")])[0],
    ]
    retriever = TfidfRetriever()
    retriever.fit(chunks)
    results = retriever.search("image classification neural networks", top_k=2)
    assert results
    assert results[0].chunk.source == "vision.pdf"


def test_summary_returns_original_sentences():
    text = (
        "Machine learning models learn patterns from training data. "
        "Neural networks contain layers of connected computational units. "
        "A balanced dataset can improve model evaluation. "
    )
    summary = extractive_summary(text, max_sentences=2)
    assert 1 <= len(summary) <= 2
    assert all(sentence in text for sentence in summary)


def test_document_statistics_and_terms():
    pages = [PageText("notes.txt", 1, "Python Python machine learning models")]
    assert document_stats(pages)["words"] == 5
    assert top_terms(pages[0].text)[0] == ("python", 2)
