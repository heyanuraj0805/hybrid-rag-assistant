"""Qdrant Cloud + BM25 Hybrid Retriever with workspace isolation, 24h TTL purge, and FlashRank."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Callable, Iterable, Optional
import uuid

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from google import genai
from google.genai import types
import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

from ingestion import DocumentChunk


COLLECTION_NAME = "rag_documents"
VECTOR_SIZE = 768
PRIMARY_EMBEDDING_MODEL = "text-embedding-004"
FALLBACK_EMBEDDING_MODEL = "gemini-embedding-001"
EMBED_BATCH_SIZE = 50
EMBED_MAX_WORKERS = 2
MAX_RETRY_SLEEP = 15.0
EMBED_BACKOFF_SCHEDULE = (10.0, 15.0)
FLASHRANK_MODEL_NAME = "ms-marco-MiniLM-L-12-v2"
TTL_SECONDS = 24 * 60 * 60  # 24 hours

_TOKEN_RE = re.compile(r"\w+")
_RETRY_AFTER_RE = re.compile(r"retry(?:\s+in\s+|Delay['\":\s]+)(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)


@dataclass
class RetrievedChunk:
    """A retrieved document chunk along with its retrieval and reranking scores."""

    chunk: DocumentChunk
    rerank_score: float
    rrf_score: float
    dense_score: float | None = None
    bm25_score: float | None = None


def get_config_value(key: str, default: str = "") -> str:
    """Resolve a configuration value from environment variables."""
    val = os.getenv(key, "").strip()
    return val if val else default


def tokenize(text: str) -> list[str]:
    """Fast regex word tokenizer for BM25."""
    return _TOKEN_RE.findall(text.lower())


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    rrf_k: int = 60,
    top_n: int = 10,
) -> list[tuple[str, float]]:
    """Fuse ranked chunk lists via RRF; k=60 dampens rank outliers across heterogeneous scorers."""
    scores: dict[str, float] = {}
    for ranked_ids in ranked_lists:
        for rank_idx, chunk_id in enumerate(ranked_ids, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank_idx)

    sorted_items = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return sorted_items[:top_n]


def load_reranker(model_name: str = FLASHRANK_MODEL_NAME) -> Ranker:
    """Load the lightweight ONNX FlashRank reranker."""
    return Ranker(model_name=model_name)


def make_point_id(workspace_id: str, chunk_id: str) -> str:
    """Create a deterministic UUID string for Qdrant Cloud point IDs."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{workspace_id}::{chunk_id}"))


class QdrantHybridRetriever:
    """Multi-tenant hybrid retriever backed by Qdrant Cloud, Google embeddings, BM25, and FlashRank."""

    def __init__(
        self,
        qdrant_url: str,
        qdrant_api_key: str | None,
        gemini_api_key: str,
        reranker: Ranker | None = None,
        qdrant_client: QdrantClient | None = None,
        genai_client: genai.Client | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        if not qdrant_url or not qdrant_url.strip():
            raise ValueError("QDRANT_URL is required.")
        if not gemini_api_key or not gemini_api_key.strip():
            raise ValueError("GEMINI_API_KEY is required for embeddings.")

        self.collection_name = collection_name
        self.reranker = reranker
        self.embedding_model = PRIMARY_EMBEDDING_MODEL

        if qdrant_client is not None:
            self.qdrant = qdrant_client
        elif qdrant_url.strip() == ":memory:":
            self.qdrant = QdrantClient(":memory:")
        else:
            self.qdrant = QdrantClient(
                url=qdrant_url.strip(),
                api_key=(qdrant_api_key or "").strip() or None,
                timeout=60,
            )

        self.genai_client = genai_client or genai.Client(
            api_key=gemini_api_key.strip(),
            http_options=types.HttpOptions(timeout=25000),
        )

        # Keep a per-workspace BM25 index synced from Qdrant so shared passcodes match across sessions.
        self._bm25_cache: dict[str, tuple[list[DocumentChunk], dict[str, DocumentChunk], BM25Okapi]] = {}
        self._query_cache: dict[str, list[float]] = {}
        self.last_timings_ms: dict[str, float] = {}

        self.ensure_collection()

    def ensure_collection(self) -> None:
        """Create `rag_documents` (768-dim Cosine) and payload indexes if missing."""
        if not self.qdrant.collection_exists(self.collection_name):
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=VECTOR_SIZE,
                    distance=models.Distance.COSINE,
                ),
            )

        for field_name, field_schema in (
            ("workspace_id", models.PayloadSchemaType.KEYWORD),
            ("created_at", models.PayloadSchemaType.INTEGER),
        ):
            try:
                self.qdrant.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                )
            except Exception:
                # Collection already has the index, or :memory: client skips server-side indexes.
                pass

    def purge_expired_points(self, ttl_seconds: int = TTL_SECONDS, now_ts: int | None = None) -> None:
        """Delete all Qdrant points older than 24 hours."""
        current_ts = now_ts if now_ts is not None else int(time.time())
        cutoff = current_ts - ttl_seconds
        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="created_at",
                            range=models.Range(lt=cutoff),
                        )
                    ]
                )
            ),
        )
        self._bm25_cache.clear()

    def delete_workspace_documents(self, workspace_id: str) -> None:
        """Immediately delete all Qdrant points belonging to `workspace_id`."""
        self.qdrant.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="workspace_id",
                            match=models.MatchValue(value=workspace_id),
                        )
                    ]
                )
            ),
        )
        self._bm25_cache.pop(workspace_id, None)

    @staticmethod
    def _extract_retry_delay(exc: Exception, default_delay: float) -> float:
        """Use API-suggested retry delay capped at 15s so the UI never stalls."""
        match = _RETRY_AFTER_RE.search(str(exc))
        if match:
            try:
                parsed = float(match.group(1))
                return max(1.0, min(parsed + 1.0, MAX_RETRY_SLEEP))
            except ValueError:
                pass
        return min(default_delay, MAX_RETRY_SLEEP)

    def _embed_batch_with_notes(
        self,
        texts: list[str],
        task_type: str,
    ) -> tuple[list[list[float]], list[str]]:
        """Pure Python/API batch embedder safe for worker threads (no UI or callback side-effects)."""
        max_attempts = len(EMBED_BACKOFF_SCHEDULE) + 1
        last_exc: Exception | None = None
        notes: list[str] = []

        for attempt in range(max_attempts):
            model_name = self.embedding_model
            try:
                response = self.genai_client.models.embed_content(
                    model=model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=VECTOR_SIZE,
                    ),
                )
                return [list(emb.values) for emb in response.embeddings], notes
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()

                if model_name != FALLBACK_EMBEDDING_MODEL and (
                    "404" in err_str or "not found" in err_str or "deprecated" in err_str
                ):
                    self.embedding_model = FALLBACK_EMBEDDING_MODEL
                    continue

                is_rate_limit = (
                    "429" in err_str
                    or "resource_exhausted" in err_str
                    or "rate limit" in err_str
                    or "quota" in err_str
                )
                if is_rate_limit and attempt < len(EMBED_BACKOFF_SCHEDULE):
                    delay = self._extract_retry_delay(exc, EMBED_BACKOFF_SCHEDULE[attempt])
                    notes.append(
                        f"Rate limited by Gemini Free Tier — retrying in {delay:.0f}s..."
                    )
                    time.sleep(delay)
                    continue

                raise

        if last_exc is not None:
            raise last_exc
        return [], notes

    def _embed_batch(
        self,
        texts: list[str],
        task_type: str,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> list[list[float]]:
        """Single-batch embed wrapper that emits collected status notes after completion."""
        vectors, notes = self._embed_batch_with_notes(texts, task_type=task_type)
        if on_status is not None:
            for note in notes:
                on_status(note)
        return vectors

    def _embed_batch_worker(
        self,
        batch_index: int,
        texts: list[str],
    ) -> tuple[int, list[list[float]], list[str]]:
        """Worker entrypoint: executes pure API calls only and returns (batch_index, vectors, notes)."""
        vectors, notes = self._embed_batch_with_notes(texts, task_type="RETRIEVAL_DOCUMENT")
        return batch_index, vectors, notes

    def _embed_documents_batched(
        self,
        texts: list[str],
        on_progress: Optional[Callable[[int, int], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ) -> list[list[float]]:
        """Embed batches of 50 with max_workers=2; execute UI callbacks strictly on main thread."""
        batches = [
            texts[i : i + EMBED_BATCH_SIZE]
            for i in range(0, len(texts), EMBED_BATCH_SIZE)
        ]
        total_batches = len(batches)
        if total_batches == 0:
            return []

        if total_batches == 1:
            vecs, notes = self._embed_batch_with_notes(batches[0], task_type="RETRIEVAL_DOCUMENT")
            if on_status is not None:
                for note in notes:
                    on_status(note)
            if on_progress is not None:
                on_progress(1, 1)
            return vecs

        ordered_results: list[list[list[float]] | None] = [None] * total_batches
        workers = min(EMBED_MAX_WORKERS, total_batches)
        completed = 0

        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(self._embed_batch_worker, idx, batch): idx
                for idx, batch in enumerate(batches)
            }
            for future in as_completed(futures):
                submitted_idx = futures[future]
                try:
                    batch_idx, batch_vecs, notes = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f"Embedding batch {submitted_idx + 1}/{total_batches} failed "
                        f"({type(exc).__name__}): {repr(exc)}"
                    ) from exc

                ordered_results[batch_idx] = batch_vecs
                completed += 1
                # Call UI callbacks strictly on the main thread, never inside worker threads.
                if on_status is not None and notes:
                    on_status(notes[-1])
                if on_progress is not None:
                    on_progress(completed, total_batches)

        vectors: list[list[float]] = []
        for batch_vecs in ordered_results:
            if batch_vecs:
                vectors.extend(batch_vecs)
        return vectors

    def _embed_query(self, query: str) -> list[float]:
        cached = self._query_cache.get(query)
        if cached is not None:
            return cached

        vec = self._embed_batch([query], task_type="RETRIEVAL_QUERY")[0]
        if len(self._query_cache) > 256:
            self._query_cache.clear()
        self._query_cache[query] = vec
        return vec

    @staticmethod
    def _build_bm25(chunks: list[DocumentChunk]) -> tuple[list[DocumentChunk], dict[str, DocumentChunk], BM25Okapi]:
        tokenized = [tokenize(c.text) for c in chunks]
        if not any(tokenized):
            tokenized = [["empty"] for _ in chunks]
        by_id = {c.chunk_id: c for c in chunks}
        return chunks, by_id, BM25Okapi(tokenized)

    def index_chunks(
        self,
        chunks: Iterable[DocumentChunk],
        workspace_id: str,
        now_ts: Optional[int] = None,
        on_embed_progress: Optional[Callable[[int, int], None]] = None,
        on_embed_status: Optional[Callable[[str], None]] = None,
    ) -> int:
        """Embed chunks in batches of 100 and upsert into Qdrant Cloud with workspace isolation."""
        chunk_list = list(chunks)
        if not chunk_list:
            raise ValueError("Cannot index an empty list of chunks.")

        timestamp = now_ts if now_ts is not None else int(time.time())
        texts = [c.text for c in chunk_list]
        vectors = self._embed_documents_batched(
            texts,
            on_progress=on_embed_progress,
            on_status=on_embed_status,
        )

        points = [
            models.PointStruct(
                id=make_point_id(workspace_id, chunk.chunk_id),
                vector=vec,
                payload={
                    "workspace_id": workspace_id,
                    "created_at": timestamp,
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "filename": chunk.filename,
                    "page": int(chunk.page),
                    "chunk_index": int(chunk.chunk_index),
                },
            )
            for chunk, vec in zip(chunk_list, vectors)
        ]

        # Upsert to Qdrant in batches of 100 points for low latency and payload safety.
        for start in range(0, len(points), 100):
            end = min(start + 100, len(points))
            try:
                self.qdrant.upsert(
                    collection_name=self.collection_name,
                    points=points[start:end],
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Qdrant upsert failed for points {start}..{end} "
                    f"({type(exc).__name__}): {repr(exc)}"
                ) from exc

        # Refresh workspace-scoped BM25 index (including any prior non-expired docs in workspace)
        self.sync_workspace_bm25(workspace_id)
        return len(chunk_list)

    def sync_workspace_bm25(self, workspace_id: str, now_ts: int | None = None) -> int:
        """Load non-expired chunks strictly for `workspace_id` from Qdrant to build BM25."""
        # Enforce workspace isolation and 24h TTL on query in case background purge has not run.
        cutoff = (now_ts if now_ts is not None else int(time.time())) - TTL_SECONDS
        workspace_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="workspace_id",
                    match=models.MatchValue(value=workspace_id),
                ),
                models.FieldCondition(
                    key="created_at",
                    range=models.Range(gte=cutoff),
                ),
            ]
        )

        chunks_by_id: dict[str, DocumentChunk] = {}
        offset = None
        while True:
            records, offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                scroll_filter=workspace_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                cid = str(payload.get("chunk_id", rec.id))
                chunks_by_id[cid] = DocumentChunk(
                    chunk_id=cid,
                    text=str(payload.get("text", "")),
                    filename=str(payload.get("filename", "document.pdf")),
                    page=int(payload.get("page", 1)),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            if offset is None:
                break

        chunk_list = list(chunks_by_id.values())
        if not chunk_list:
            self._bm25_cache.pop(workspace_id, None)
            return 0

        self._bm25_cache[workspace_id] = self._build_bm25(chunk_list)
        return len(chunk_list)

    def workspace_has_documents(self, workspace_id: str) -> bool:
        """Return True if the current workspace has indexed documents."""
        if workspace_id in self._bm25_cache:
            return bool(self._bm25_cache[workspace_id][0])
        return self.sync_workspace_bm25(workspace_id) > 0

    def _dense_search(
        self,
        query: str,
        workspace_id: str,
        top_k: int,
        now_ts: int | None = None,
    ) -> tuple[dict[str, float], dict[str, DocumentChunk]]:
        """Query Qdrant Cloud strictly filtered by `workspace_id` and 24h validity."""
        # Enforce workspace isolation and 24h TTL on query in case background purge has not run.
        cutoff = (now_ts if now_ts is not None else int(time.time())) - TTL_SECONDS
        query_vec = self._embed_query(query)

        workspace_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="workspace_id",
                    match=models.MatchValue(value=workspace_id),
                ),
                models.FieldCondition(
                    key="created_at",
                    range=models.Range(gte=cutoff),
                ),
            ]
        )

        response = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=workspace_filter,
            limit=top_k,
            with_payload=True,
        )

        dense_scores: dict[str, float] = {}
        chunks_found: dict[str, DocumentChunk] = {}
        for point in response.points:
            payload = point.payload or {}
            cid = str(payload.get("chunk_id", point.id))
            dense_scores[cid] = float(point.score)
            chunks_found[cid] = DocumentChunk(
                chunk_id=cid,
                text=str(payload.get("text", "")),
                filename=str(payload.get("filename", "document.pdf")),
                page=int(payload.get("page", 1)),
                chunk_index=int(payload.get("chunk_index", 0)),
            )
        return dense_scores, chunks_found

    def _sparse_search(
        self,
        query: str,
        workspace_id: str,
        top_k: int,
    ) -> tuple[dict[str, float], dict[str, DocumentChunk]]:
        """Run BM25 keyword search strictly over the active workspace's documents."""
        if workspace_id not in self._bm25_cache:
            self.sync_workspace_bm25(workspace_id)
        if workspace_id not in self._bm25_cache:
            return {}, {}

        chunks, by_id, bm25 = self._bm25_cache[workspace_id]
        query_tokens = tokenize(query)
        if not query_tokens or not chunks:
            return {}, by_id

        scores = np.asarray(bm25.get_scores(query_tokens), dtype=np.float32)
        positive_indices = np.flatnonzero(scores > 0)
        if len(positive_indices) == 0:
            return {}, by_id

        if len(positive_indices) <= top_k:
            ordered = positive_indices[np.argsort(-scores[positive_indices])]
        else:
            pos_scores = scores[positive_indices]
            part = np.argpartition(-pos_scores, top_k - 1)[:top_k]
            ordered = positive_indices[part[np.argsort(-pos_scores[part])]]

        sparse_scores = {
            chunks[int(idx)].chunk_id: float(scores[int(idx)])
            for idx in ordered
        }
        return sparse_scores, by_id

    def retrieve(
        self,
        query: str,
        workspace_id: str,
        top_k_dense: int = 10,
        top_k_bm25: int = 10,
        top_n_fusion: int = 10,
        top_k_rerank: int = 4,
        purge_expired: bool = True,
    ) -> list[RetrievedChunk]:
        """Run workspace-isolated hybrid search + RRF + FlashRank reranking (top 4)."""
        t_start = time.perf_counter()

        if purge_expired:
            try:
                self.purge_expired_points()
            except Exception:
                pass

        t0 = time.perf_counter()
        dense_scores, dense_chunks = self._dense_search(
            query=query,
            workspace_id=workspace_id,
            top_k=top_k_dense,
        )
        dense_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        sparse_scores, sparse_chunks = self._sparse_search(
            query=query,
            workspace_id=workspace_id,
            top_k=top_k_bm25,
        )
        bm25_ms = (time.perf_counter() - t1) * 1000.0

        all_chunks = {**sparse_chunks, **dense_chunks}
        if not all_chunks:
            self.last_timings_ms = {
                "dense_ms": dense_ms,
                "bm25_ms": bm25_ms,
                "rerank_ms": 0.0,
                "total_ms": (time.perf_counter() - t_start) * 1000.0,
            }
            return []

        fused = reciprocal_rank_fusion(
            ranked_lists=[list(dense_scores.keys()), list(sparse_scores.keys())],
            rrf_k=60,
            top_n=top_n_fusion,
        )
        candidate_ids = [cid for cid, _ in fused if cid in all_chunks]
        if not candidate_ids:
            return []

        rrf_score_map = dict(fused)

        t2 = time.perf_counter()
        if self.reranker is not None and len(candidate_ids) > 1:
            passages = [{"id": cid, "text": all_chunks[cid].text} for cid in candidate_ids]
            reranked = self.reranker.rerank(RerankRequest(query=query, passages=passages))
            rerank_score_map = {item["id"]: float(item["score"]) for item in reranked}
            ordered_ids = [item["id"] for item in reranked[:top_k_rerank]]
        else:
            rerank_score_map = {cid: rrf_score_map[cid] for cid in candidate_ids}
            ordered_ids = candidate_ids[:top_k_rerank]
        rerank_ms = (time.perf_counter() - t2) * 1000.0

        results = [
            RetrievedChunk(
                chunk=all_chunks[cid],
                rerank_score=rerank_score_map.get(cid, rrf_score_map[cid]),
                rrf_score=rrf_score_map[cid],
                dense_score=dense_scores.get(cid),
                bm25_score=sparse_scores.get(cid),
            )
            for cid in ordered_ids
            if cid in all_chunks
        ]

        self.last_timings_ms = {
            "dense_ms": dense_ms,
            "bm25_ms": bm25_ms,
            "rerank_ms": rerank_ms,
            "total_ms": (time.perf_counter() - t_start) * 1000.0,
        }
        return results
