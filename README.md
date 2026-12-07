# PaperPilot — AI Research Paper Assistant

PaperPilot is a Python-based research assistant that helps students explore PDF papers and notes. Upload documents, search for relevant passages, inspect evidence with page references, and generate short extractive summaries.

> **How the AI works:** PaperPilot uses TF-IDF (word and phrase weighting) with cosine similarity for retrieval, plus extractive sentence ranking for summaries. It does not pretend to generate answers with an LLM: the Q&A panel surfaces the most relevant source passages so you can verify the evidence yourself.

## Features

- Upload multiple PDF and TXT documents in one session.
- Extract PDF text page by page and keep page references.
- Split long pages into overlapping chunks for better retrieval.
- Search across all uploaded documents using TF-IDF + cosine similarity.
- Ask a question and see the strongest evidence passages with document and page citations.
- Generate a concise extractive summary for each document.
- View document statistics and compare the most distinctive terms across documents.
- Runs locally; uploaded document text is processed in the Streamlit session and is not sent to an external AI API.

## Tech stack

- **Python 3.10+**
- **Streamlit** — interactive web interface
- **PyMuPDF** — PDF text extraction
- **scikit-learn** — TF-IDF vectorization and cosine similarity
- **pytest** — unit tests

## Project structure

```text
PaperPilot/
├── app.py
├── src/
│   ├── __init__.py
│   ├── document_loader.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── summarizer.py
│   └── analytics.py
├── tests/
│   └── test_core.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### Windows (PowerShell)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## How it works

1. **Load:** PyMuPDF extracts text from each PDF page. TXT files are decoded as UTF-8 with a fallback.
2. **Chunk:** Each page is split into overlapping text chunks. Every chunk retains its source filename and page number.
3. **Index:** TF-IDF converts chunks into weighted word/phrase vectors.
4. **Retrieve:** A question is vectorized and compared with document chunks using cosine similarity. The highest-scoring passages are shown as evidence.
5. **Summarize:** An extractive ranker scores sentences by their TF-IDF relationship to the document and selects the strongest sentences.

## Responsible use and limitations

- Retrieval scores indicate textual similarity, not factual correctness.
- A high similarity score is not a measure of paper quality.
- Scanned/image-only PDFs may not contain extractable text; OCR is not included.
- Summaries are extractive, so they select original sentences rather than writing new claims.
- Always open the cited paper page and verify important information before using it in academic work.

## Run tests

```bash
pytest -q
```

## Future improvements

- Optional local embedding models for semantic retrieval.
- OCR support for scanned papers.
- Citation export (BibTeX) and reference metadata extraction.
- Optional LLM answer generation with source-grounding and explicit API-key configuration.

## License

MIT
