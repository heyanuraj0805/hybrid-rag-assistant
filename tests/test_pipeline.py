"""Comprehensive mocked unit tests for in-memory PDFs, Qdrant isolation/TTL, Gemini+Groq, and rate limits."""

from __future__ import annotations

import inspect
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import pytest
import pymupdf as fitz
from qdrant_client import QdrantClient

from ingestion import (
    MAX_FILES_PER_BATCH,
    DocumentChunk,
    extract_chunks_from_pdf,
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


def _keyword_vector(text: str) -> list[float]:
    vec = [0.0] * 768
    low = text.lower()
    if "alpha" in low or "apple" in low:
        vec[0] = 1.0
    elif "beta" in low or "secret" in low:
        vec[1] = 1.0
    else:
        vec[2] = 1.0
    return vec


class FakeGenAIEmbeddingsClient:
    def __init__(self, fail_primary_404: bool = False):
        self.calls = []
        self.fail_primary_404 = fail_primary_404
        self.models = self

    def embed_content(self, model, contents, config):
        self.calls.append((model, len(contents)))
        if self.fail_primary_404 and model == "text-embedding-004":
            raise RuntimeError("404 NOT_FOUND: text-embedding-004 is deprecated")
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_keyword_vector(t)) for t in contents]
        )


def test_sanitize_filename_and_batch_limit():
    assert sanitize_filename("../../etc/passwd") == "passwd.pdf"
    assert sanitize_filename("C:\\Users\\test\\my report (final).pdf") == "my report _final_.pdf"
    assert sanitize_filename("...") == "document.pdf"

    too_many = [SimpleNamespace(name=f"f{i}.pdf", seek=lambda *_: None, read=lambda: b"") for i in range(26)]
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


def test_qdrant_workspace_isolation_24h_ttl_and_delete(monkeypatch):
    assert "on_embed_progress" in inspect.signature(QdrantHybridRetriever.index_chunks).parameters
    assert "on_embed_status" in inspect.signature(QdrantHybridRetriever.index_chunks).parameters
    sleeps = []
    monkeypatch.setattr("retriever.time.sleep", lambda s: sleeps.append(s))

    qdrant = QdrantClient(":memory:")
    fake_genai = FakeGenAIEmbeddingsClient(fail_primary_404=True)

    retriever = QdrantHybridRetriever(
        qdrant_url=":memory:",
        qdrant_api_key="",
        gemini_api_key="test-key",
        reranker=None,
        qdrant_client=qdrant,
        genai_client=fake_genai,
    )
    assert qdrant.collection_exists(COLLECTION_NAME)

    now = int(time.time())
    # Index 105 chunks into ws-a to verify parallel batching (50 + 50 + 5) with zero artificial sleep
    ws_a_chunks = [
        DocumentChunk(f"a.pdf::p1::c{i}", f"Alpha project detail {i}.", "a.pdf", 1, i)
        for i in range(105)
    ]
    embed_progress = []
    retriever.index_chunks(
        ws_a_chunks,
        workspace_id="ws-a",
        now_ts=now,
        on_embed_progress=lambda b, tot: embed_progress.append((b, tot)),
    )
    assert any(batch_len == 50 for _, batch_len in fake_genai.calls)
    assert embed_progress == [(1, 3), (2, 3), (3, 3)]
    assert sleeps == []

    # Index confidential doc into ws-b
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

    # Case 1: Gemini succeeds
    monkeypatch.setattr("llm._call_gemini", lambda prompt, api_key, model_name: "Qdrant is free [doc.pdf, Page 2].")
    ans, provider = generate_grounded_answer(
        query="Is Qdrant free?",
        retrieved_chunks=retrieved,
        gemini_api_key="gem-key",
        groq_api_key="groq-key",
    )
    assert ans == "Qdrant is free [doc.pdf, Page 2]."
    assert PRIMARY_GEMINI_MODEL in provider

    # Case 2: Gemini throws 429 -> automatically falls back to Groq llama-3.3-70b-versatile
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

    # 21st question within the same hour must be blocked
    allowed, rem, retry, timestamps = check_and_record_rate_limit(timestamps, now_ts=base_time + 100)
    assert allowed is False
    assert rem == 0
    assert retry > 0

    # After 3601 seconds, quota resets
    allowed_after, _, _, _ = check_and_record_rate_limit(timestamps, now_ts=base_time + 3601)
    assert allowed_after is True


def test_embedding_429_exponential_backoff_retry(monkeypatch):
    sleep_calls = []
    monkeypatch.setattr("retriever.time.sleep", lambda secs: sleep_calls.append(secs))

    class Flaky429Client:
        def __init__(self):
            self.attempts = 0
            self.models = self

        def embed_content(self, model, contents, config):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            if self.attempts == 2:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Please retry in 22.5s")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=_keyword_vector(t)) for t in contents]
            )

    qdrant = QdrantClient(":memory:")
    flaky = Flaky429Client()
    retriever = QdrantHybridRetriever(
        qdrant_url=":memory:",
        qdrant_api_key="",
        gemini_api_key="test-key",
        reranker=None,
        qdrant_client=qdrant,
        genai_client=flaky,
    )

    status_messages = []
    vecs = retriever._embed_batch(
        ["Alpha chunk"],
        task_type="RETRIEVAL_DOCUMENT",
        on_status=lambda msg: status_messages.append(msg),
    )
    assert len(vecs) == 1
    assert flaky.attempts == 3
    # Attempt 1 -> default 10s; attempt 2 -> 22.5s capped at MAX_RETRY_SLEEP=15.0s
    assert sleep_calls == [10.0, 15.0]
    assert len(status_messages) == 2
    assert all("Rate limited by Gemini Free Tier — retrying in" in m for m in status_messages)


def test_qdrant_timeout_60_and_parallel_worker_error_context(monkeypatch):
    captured = {}

    class FakeQdrantRemote:
        def __init__(self, url, api_key=None, timeout=None):
            captured["url"] = url
            captured["api_key"] = api_key
            captured["timeout"] = timeout

        def collection_exists(self, name):
            return True

        def create_payload_index(self, **kwargs):
            pass

    monkeypatch.setattr("retriever.QdrantClient", FakeQdrantRemote)

    class EmptyTimeoutClient:
        def __init__(self):
            self.models = self

        def embed_content(self, model, contents, config):
            # Empty exception message simulates httpx/socket TimeoutError() where str(e) == ""
            raise TimeoutError()

    remote_retriever = QdrantHybridRetriever(
        qdrant_url="https://example.cloud.qdrant.io",
        qdrant_api_key="q-key",
        gemini_api_key="g-key",
        reranker=None,
        genai_client=EmptyTimeoutClient(),
    )
    assert captured == {
        "url": "https://example.cloud.qdrant.io",
        "api_key": "q-key",
        "timeout": 60,
    }

    # 100 texts -> 2 parallel batches (50 + 50) -> worker TimeoutError() must surface with context
    texts = [f"chunk {i}" for i in range(100)]
    with pytest.raises(RuntimeError, match=r"Embedding batch \d+/2 failed \(TimeoutError\): TimeoutError\(\)"):
        remote_retriever._embed_documents_batched(texts)

    # Also verify default genai.Client configures 25s HTTP timeout (25000 ms)
    default_client_retriever = QdrantHybridRetriever(
        qdrant_url=":memory:",
        qdrant_api_key="",
        gemini_api_key="test-key",
        reranker=None,
        qdrant_client=QdrantClient(":memory:"),
    )
    assert default_client_retriever.genai_client._api_client._http_options.timeout == 25000


def test_callbacks_run_strictly_on_main_thread_and_no_streamlit_in_backend(monkeypatch):
    root = Path(__file__).resolve().parent.parent
    for module_name in ("ingestion.py", "retriever.py", "llm.py"):
        source = (root / module_name).read_text(encoding="utf-8")
        assert "import streamlit" not in source
        assert "from streamlit" not in source

    monkeypatch.setattr("retriever.time.sleep", lambda _: None)

    class FlakyParallelClient:
        def __init__(self):
            self.lock = threading.Lock()
            self.failed_once = False
            self.models = self

        def embed_content(self, model, contents, config):
            with self.lock:
                if not self.failed_once:
                    self.failed_once = True
                    raise RuntimeError("429 RESOURCE_EXHAUSTED: retry in 10s")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=_keyword_vector(t)) for t in contents]
            )

    qdrant = QdrantClient(":memory:")
    retriever = QdrantHybridRetriever(
        qdrant_url=":memory:",
        qdrant_api_key="",
        gemini_api_key="test-key",
        reranker=None,
        qdrant_client=qdrant,
        genai_client=FlakyParallelClient(),
    )

    main_tid = threading.main_thread().ident
    progress_threads = []
    status_threads = []

    def _on_progress(done, total):
        progress_threads.append(threading.current_thread().ident)

    def _on_status(msg):
        status_threads.append((threading.current_thread().ident, msg))

    chunks = [
        DocumentChunk(f"doc.pdf::p1::c{i}", f"Alpha item {i}", "doc.pdf", 1, i)
        for i in range(120)
    ]
    retriever.index_chunks(
        chunks,
        workspace_id="ws-thread-test",
        on_embed_progress=_on_progress,
        on_embed_status=_on_status,
    )

    assert len(progress_threads) == 3
    assert all(tid == main_tid for tid in progress_threads)
    assert len(status_threads) == 1
    assert status_threads[0][0] == main_tid
    assert "Rate limited by Gemini Free Tier" in status_threads[0][1]
