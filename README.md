# DocVault — Private Document Search

## Overview

DocVault is a multi-tenant Retrieval-Augmented Generation (RAG) application for searching private PDF collections. Uploaded documents are parsed strictly in memory, isolated per workspace in Qdrant Cloud, queried via hybrid dense-sparse retrieval with lightweight ONNX reranking, and answered by Gemini with mandatory inline `[Filename, Page X]` citations.

## System Architecture

```text
  PDF Upload (<= 25 files, in-memory BytesIO)
       │
       ▼
  ThreadPoolExecutor + PyMuPDF ──► 1500-char chunks (200-char overlap)
       │
       ├──────────────────────────────────────┐
       ▼                                      ▼
  FastEmbed ONNX (bge-small, 384-dim)   Workspace-Scoped BM25
       │                                      │
       ▼                                      │
  Qdrant Cloud (`rag_documents`)              │
  [filter: workspace_id + created_at >= 24h]  │
       │                                      │
       └──────────────► Reciprocal Rank Fusion (k=60, top 10)
                                 │
                                 ▼
                        FlashRank ONNX Reranker (top 4)
                                 │
                                 ▼
                        Gemini 2.5 Flash (primary)
                          └─► on 429/error ─► Groq Llama-3.3-70B (fallback)
                                 │
                                 ▼
                        Grounded Answer + [Filename, Page X] Citations
```

## Key Engineering Decisions

- **Hybrid Search + FastEmbed + FlashRank over PyTorch Cross-Encoders:** Running `sentence-transformers` and `torch` locally adds ~20 seconds to cold starts and pushes memory over 1 GB on small containers. Using `fastembed` (`BAAI/bge-small-en-v1.5`, 384-dim on `onnxruntime`) for embeddings and `FlashRank` (`ms-marco-MiniLM-L-12-v2` on `onnxruntime`) for reranking keeps RAM under 500 MB, embeds PDFs locally in under a second with zero API rate limits, and reserves Gemini API calls strictly for final answer generation. Combining Qdrant cosine similarity with `BM25Okapi` via Reciprocal Rank Fusion (`k=60`) preserves exact keyword matching for IDs, codes, and proper nouns that dense embeddings often miss.
- **Qdrant Workspace Filtering + 24-Hour TTL:** Every point stores `workspace_id` (`KEYWORD` index) and `created_at` (`INTEGER` Unix timestamp index). Every search and BM25 sync filters strictly on `workspace_id`, preventing cross-session data leakage while allowing users who share a custom passcode to query the same workspace. A 24-hour TTL purge runs on startup and retrieval, supplemented by an immediate per-workspace delete action.
- **In-Memory Ingestion & Credential Isolation:** PDFs are read from `BytesIO` buffers and never written to disk. Server credentials in `.env` or `st.secrets` are resolved strictly on the backend and never pre-filled into Streamlit input widgets.

## Local Setup

1. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure `.env` from `.env.example` (or add secrets to `.streamlit/secrets.toml`):
   ```bash
   cp .env.example .env
   ```
4. Run unit tests and launch the application:
   ```bash
   pytest -v
   streamlit run app.py
   ```

## Environment Variables

| Variable | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `GEMINI_API_KEY` | Yes | — | Google AI Studio key for embeddings and `gemini-2.5-flash` generation |
| `QDRANT_URL` | Yes | — | Qdrant Cloud cluster URL (`https://<cluster>.cloud.qdrant.io`) |
| `QDRANT_API_KEY` | Yes | — | Qdrant cluster database API key with read/write access |
| `GROQ_API_KEY` | No | — | Optional Groq key enabling automatic fallback to `llama-3.3-70b-versatile` on Gemini 429/errors |
