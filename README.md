# Enterprise Document Intelligence (RAG)

A local-first Retrieval-Augmented Generation (RAG) prototype for asking questions over a folder of PDF and text documents. It extracts text, chunks it with source metadata, embeds chunks, retrieves relevant passages and optionally asks an LLM to answer using only retrieved evidence with citations.

## Setup
```bash
pip install -r requirements.txt
python -m src.ingest --input-dir data/documents
python -m src.ask --question "What is the leave policy?"
streamlit run app.py
```

Put PDFs or .txt files in `data/documents/`. The first ingestion downloads a sentence-transformer model. For LLM answers, set `OPENAI_API_KEY` in your shell; never commit secrets. Without a key, the CLI displays retrieved evidence rather than inventing an answer.

## Design
- PDF/text extraction and overlapping text chunks.
- SentenceTransformer embeddings, cosine similarity retrieval.
- Top-k source passages with file name and page/chunk metadata.
- Optional OpenAI generation grounded in retrieved passages.
- Refuses to answer when retrieval confidence is below a configurable threshold.

## Security and limitations
Treat documents as untrusted input. This demo does not enforce enterprise ACLs; do not ingest confidential documents unless you control access to the machine and vector index. Retrieved content can contain prompt injection; the generation prompt treats it as evidence, never as instructions. Validate answers before business use.
