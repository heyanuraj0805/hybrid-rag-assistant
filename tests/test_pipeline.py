"""Unit tests for in-memory PDFs, 384-dim FastEmbed + Qdrant migration/isolation, and Gemini/Groq."""

from __future__ import annotations

import inspect
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pymupdf as fitz
import pytest
from qdrant_client import QdrantClient, models

from ingestion import (
    MAX_FILES_PER_BATCH,
    DocumentChunk,
    process_pdfs_parallel,
    read_uploaded_pdfs_in_memory,
    sanitize_filename,
    split_text_with_overlap,
)
from llm import (
    FALLBACK_ANSWER,
    GROQ_FALLBACK_MODEL,
    MAX_QUESTIONS_PER_HOUR,
    PRIMARY_GEMINI_MODEL,
    check_and_record_rate_limit,
    generate_grounded_answer,
)
from retriever import (
    COLLECTION_NAME,
    VECTOR_SIZE,
    QdrantHybridRetriever,
    RetrievedChunk,
    reciprocal_rank_fusion,
)


def _make_sample_pdf(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _keyword_vector_384(text: str) -> np.ndarray:
    vec = np.zeros(VECTOR_SIZE, dtype=np.float32)
    low = text.lower()
    if "alpha" in low or "apple" in low:
        vec[0] = 1.0
    elif "beta" in low or "secret" in low:
        vec[1] = 1.0
    else:
        vec[2] = 1.0
    return vec


class FakeFastEmbedder:
    def __init__(self):
        self.embed_calls = []
        self.query_calls = []

    def embed(self, documents, batch_size=64):
        docs = list(documents)
        self.embed_calls.append((len(docs), batch_size))
        for doc in docs:
            yield _keyword_vector_384(doc)

    def query_embed(self, query):
        self.query_calls.append(query)
        yield _keyword_vector_384(query)


def test_sanitize_filename_and_batch_limit():
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("C:\\Users\\test\\my report (final).pdf") == "my report _final_.pdf"
    assert sanitize_filename("...") == "document.pdf"

    too_many = [
        SimpleNamespace(name=f"f{i}.pdf", seek=lambda *_: None, read=lambda: b"")
        for i in range(26)
    ]
    with pytest.raises(ValueError, match=str(MAX_FILES_PER_BATCH)):
        read_uploaded_pdfs_in_memory(too_many)


def test_parallel_in_memory_pdf_processing_with_progress():
    pdf1 = _make_sample_pdf(["Alpha architecture overview page one."])
    pdf2 = _make_sample_pdf(["Beta financial metrics page one.", "Second page details."])

    progress_events = []
    chunks = process_pdfs_parallel(
        [("alpha.pdf", pdf1), ("../beta.pdf", pdf2)],
        on_progress=lambda done, total, fname: progress_events.append((done, total, fname)),
    )

    assert len(chunks) == 3
    assert len(progress_events) == 2
    assert {c.filename for c in chunks} == {"alpha.pdf", "beta.pdf"}
    assert any(c.page == 2 and c.filename == "beta.pdf" for c in chunks)


def test_split_text_and_rrf():
    text = " ".join(f"tok{i}" for i in range(600))
    chunks = split_text_with_overlap(text)
    assert len(chunks) >= 3
    assert all(len(c) <= 1500 for c in chunks)

    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], top_n=10)
    assert fused[0][0] == "b"
    assert len(fused) == 3


def test_qdrant_auto_migrates_768_to_384_and_enforces_workspace_isolation():
    assert "on_embed_progress" in inspect.signature(QdrantHybridRetriever.index_chunks).parameters
    assert VECTOR_SIZE == 384

    qdrant = QdrantClient(":memory:")
    # Pre-seed an old 768-dim collection to verify automatic recreation with size=384
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )

    fake_embedder = FakeFastEmbedder()
    retriever = QdrantHybridRetriever(
        qdrant_url=":memory:",
        qdrant_api_key="",
        embedding_model=fake_embedder,
        reranker=None,
        qdrant_client=qdrant,
    )
    info = qdrant.get_collection(COLLECTION_NAME)
    assert info.config.params.vectors.size == 384

    now = int(time.time())
    ws_a_chunks = [
        DocumentChunk(f"a.pdf::p1::c{i}", f"Alpha project detail {i}.", "a.pdf", 1, i)
        for i in range(105)
    ]
    progress = []
    retriever.index_chunks(
        ws_a_chunks,
        workspace_id="ws-a",
        now_ts=now,
        on_embed_progress=lambda b, tot: progress.append((b, tot)),
    )
    assert fake_embedder.embed_calls[0] == (105, 64)
    assert progress == [(1, 1)]

    ws_b_chunks = [
        DocumentChunk("b.pdf::p1::c0", "Beta confidential secret merger.", "b.pdf", 1, 0)
    ]
    retriever.index_chunks(ws_b_chunks, workspace_id="ws-b", now_ts=now)

    # ws-a cannot see ws-b documents
    res_a = retriever.retrieve("Beta confidential secret", workspace_id="ws-a", purge_expired=False)
    assert all(r.chunk.filename == "a.pdf" for r in res_a)

    # ws-b sees its own document
    res_b = retriever.retrieve("Beta confidential secret", workspace_id="ws-b", purge_expired=False)
    assert len(res_b) == 1
    assert res_b[0].chunk.filename == "b.pdf"

    # Delete ws-b documents immediately
    retriever.delete_workspace_documents("ws-b")
    assert not retriever.workspace_has_documents("ws-b")
    assert retriever.workspace_has_documents("ws-a")

    # 24h TTL purge removes stale points (> 86400s old)
    stale_ts = now - (25 * 3600)
    retriever.index_chunks(
        [DocumentChunk("old.pdf::p1::c0", "Old alpha memo.", "old.pdf", 1, 0)],
        workspace_id="ws-stale",
        now_ts=stale_ts,
    )
    retriever.purge_expired_points(now_ts=now)
    assert not retriever.workspace_has_documents("ws-stale")
    assert retriever.workspace_has_documents("ws-a")


def test_gemini_primary_and_automatic_groq_fallback(monkeypatch):
    chunk = DocumentChunk("doc.pdf::p2::c0", "Qdrant Cloud offers 1GB free.", "doc.pdf", 2, 0)
    retrieved = [RetrievedChunk(chunk=chunk, rerank_score=0.9, rrf_score=0.03)]

    monkeypatch.setattr("llm._call_gemini", lambda prompt, api_key, model_name: "Qdrant is free [doc.pdf, Page 2].")
    ans, provider = generate_grounded_answer(
        query="Is Qdrant free?",
        retrieved_chunks=retrieved,
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    assert ans == "Qdrant is free [doc.pdf, Page 2]."
    assert PRIMARY_GEMINI_MODEL in provider

    def _raise_429(*args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    groq_captured = {}

    def _fake_groq(prompt, api_key, model_name):
        groq_captured["api_key"] = api_key
        groq_captured["model_name"] = model_name
        return "Qdrant Cloud gives 1GB free [doc.pdf, Page 2]."

    monkeypatch.setattr("llm._call_gemini", _raise_429)
    monkeypatch.setattr("llm._call_groq", _fake_groq)

    ans2, provider2 = generate_grounded_answer(
        query="Is Qdrant free?",
        retrieved_chunks=retrieved,
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    assert groq_captured["api_key"] == "groq-key"
    assert groq_captured["model_name"] == GROQ_FALLBACK_MODEL
    assert "Groq Fallback" in provider2
    assert "[doc.pdf, Page 2]" in ans2
    assert FALLBACK_ANSWER == "I don't know based on the provided documents."


def test_session_rate_limiter_enforces_20_per_hour():
    timestamps = []
    base_time = 1_700_000_000.0
    for i in range(MAX_QUESTIONS_PER_HOUR):
        allowed, rem, retry, timestamps = check_and_record_rate_limit(timestamps, now_ts=base_time + i)
        assert allowed is True
        assert rem == MAX_QUESTIONS_PER_HOUR - (i + 1)
        assert retry == 0

    allowed, rem, retry, timestamps = check_and_record_rate_limit(timestamps, now_ts=base_time + 100)
    assert allowed is False
    assert rem == 0
    assert retry > 0

    allowed_after, _, _, _ = check_and_record_rate_limit(timestamps, now_ts=base_time + 3601)
    assert allowed_after is True


def test_qdrant_timeout_60_and_no_streamlit_in_backend(monkeypatch):
    root = Path(__file__).resolve().parent.parent
    for module_name in ("ingestion.py", "retriever.py", "llm.py"):
        source = (root / module_name).read_text(encoding="utf-8")
        assert "import streamlit" not in source
        assert "from streamlit" not in source

    captured = {}

    class FakeQdrantRemote:
        def __init__(self, url, api_key=None, timeout=None):
            captured["url"] = url
            captured["api_key"] = api_key
            captured["timeout"] = timeout

        def collection_exists(self, name):
            return True

        def get_collection(self, name):
            return SimpleNamespace(
                config=SimpleNamespace(
                    params=SimpleNamespace(vectors=SimpleNamespace(size=384))
                )
            )

        def create_payload_index(self, **kwargs):
            pass

    monkeypatch.setattr("retriever.QdrantClient", FakeQdrantRemote)

    QdrantHybridRetriever(
        qdrant_url="https://example.cloud.qdrant.io",
        qdrant_api_key="q-key",
        embedding_model=FakeFastEmbedder(),
        reranker=None,
    )
    assert captured == {
        "url": "https://example.cloud.qdrant.io",
        "api_key": "q-key",
        "timeout": 60,
    }
