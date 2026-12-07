"""PaperPilot Streamlit application."""
from collections import defaultdict

import streamlit as st

from src.analytics import document_stats, top_terms
from src.chunker import split_into_chunks
from src.document_loader import load_document
from src.retriever import TfidfRetriever
from src.summarizer import extractive_summary

st.set_page_config(page_title="PaperPilot | Research Assistant", page_icon="📚", layout="wide")
st.title("📚 PaperPilot")
st.caption("A local-first AI research assistant for exploring papers and study notes.")

with st.sidebar:
    st.header("Your document library")
    uploads = st.file_uploader(
        "Upload research papers or notes",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="PDF and TXT files are supported. Scanned PDFs need OCR, which is not included yet.",
    )
    build = st.button("Process documents", type="primary", use_container_width=True)
    st.divider()
    st.caption("Privacy: documents are processed in this app session. No external AI API is used.")

if "documents" not in st.session_state:
    st.session_state.documents = {}
if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

if build:
    if not uploads:
        st.sidebar.warning("Upload at least one PDF or TXT file first.")
    else:
        documents = {}
        all_pages = []
        errors = []
        progress = st.progress(0, text="Reading documents...")
        for index, upload in enumerate(uploads, start=1):
            try:
                pages = load_document(upload.name, upload.getvalue())
                if pages:
                    documents[upload.name] = pages
                    all_pages.extend(pages)
                else:
                    errors.append(f"{upload.name}: no selectable text found")
            except ValueError as exc:
                errors.append(str(exc))
            progress.progress(index / len(uploads), text=f"Processed {index}/{len(uploads)} files")
        if all_pages:
            chunks = split_into_chunks(all_pages)
            retriever = TfidfRetriever()
            try:
                retriever.fit(chunks)
                st.session_state.documents = documents
                st.session_state.chunks = chunks
                st.session_state.retriever = retriever
                st.success(f"Indexed {len(documents)} document(s) into {len(chunks)} searchable passages.")
            except ValueError as exc:
                st.error(str(exc))
        else:
            st.error("No searchable text was extracted. Try a text-based PDF or TXT file.")
        for error in errors:
            st.warning(error)

library = st.session_state.documents
retriever = st.session_state.retriever

if not library or retriever is None:
    st.info("👈 Upload one or more PDF/TXT files in the sidebar, then select **Process documents** to begin.")
    st.markdown("#### What you can do")
    c1, c2, c3 = st.columns(3)
    c1.metric("Search", "TF-IDF", help="Find relevant passages by word and phrase similarity.")
    c2.metric("Evidence", "Page-linked", help="Every retrieved passage includes its source document and page.")
    c3.metric("Summary", "Extractive", help="Summaries use original sentences from your documents.")
    st.stop()

st.success(f"Library ready: {len(library)} document(s), {len(st.session_state.chunks)} passages.")
tab_search, tab_summary, tab_library = st.tabs(["🔎 Ask & Search", "📝 Summaries", "📊 Library insights"])

with tab_search:
    question = st.text_input("Enter a research question or search phrase", placeholder="e.g. What methods are used for image classification?")
    col_a, col_b = st.columns([1, 3])
    with col_a:
        top_k = st.slider("Evidence passages", min_value=1, max_value=10, value=5)
    if question.strip():
        results = retriever.search(question, top_k=top_k)
        if not results:
            st.warning("No close text matches found. Try different keywords or a shorter question.")
        else:
            st.caption("Results are ranked by TF-IDF cosine similarity. Scores are relevance signals, not truth or quality scores.")
            for rank, result in enumerate(results, start=1):
                chunk = result.chunk
                with st.expander(f"{rank}. {chunk.source} · Page {chunk.page} · Similarity {result.score:.3f}", expanded=(rank == 1)):
                    st.write(chunk.text)
                    st.caption(f"Source: {chunk.source}, page {chunk.page}")
    else:
        st.write("Search across every processed document. Ask a question to retrieve evidence passages.")

with tab_summary:
    selected = st.selectbox("Choose a document", list(library.keys()))
    summary_count = st.slider("Summary sentences", 2, 10, 5)
    pages = library[selected]
    full_text = "\n".join(page.text for page in pages)
    if st.button("Generate extractive summary"):
        summary = extractive_summary(full_text, max_sentences=summary_count)
        if summary:
            for sentence in summary:
                st.markdown(f"- {sentence}")
            st.caption("These are selected original sentences, not newly generated claims.")
        else:
            st.warning("Not enough readable text to summarize this document.")

with tab_library:
    rows = []
    combined_terms = defaultdict(int)
    for name, pages in library.items():
        text = "\n".join(page.text for page in pages)
        stats = document_stats(pages)
        rows.append({"Document": name, **stats})
        for term, count in top_terms(text, limit=20):
            combined_terms[term] += count
    st.dataframe(rows, use_container_width=True, hide_index=True)
    st.subheader("Frequent terms across your library")
    ranked_terms = sorted(combined_terms.items(), key=lambda item: item[1], reverse=True)[:15]
    if ranked_terms:
        st.bar_chart({"Occurrences": {term: count for term, count in ranked_terms}})
    st.caption("Term counts are simple frequency indicators; they do not measure research importance.")
