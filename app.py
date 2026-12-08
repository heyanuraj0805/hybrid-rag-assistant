from dotenv import dotenv_values, load_dotenv
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

import logging
import os
import secrets
import time
import traceback

import streamlit as st

logger = logging.getLogger(__name__)

from ingestion import (
    MAX_FILES_PER_BATCH,
    process_pdfs_parallel,
    read_uploaded_pdfs_in_memory,
)
from llm import (
    MAX_QUESTIONS_PER_HOUR,
    check_and_record_rate_limit,
    generate_grounded_answer,
    remaining_quota,
)
from retriever import (
    FLASHRANK_MODEL_NAME,
    QdrantHybridRetriever,
    RetrievedChunk,
    load_reranker,
)


st.set_page_config(
    page_title="DocVault — Private Document Search",
    layout="wide",
)

_CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1080px;
}
.dv-subtitle {
    color: #94a3b8;
    font-size: 0.92rem;
    margin-top: -0.5rem;
    margin-bottom: 1.5rem;
}
div[data-testid="stSidebar"] div.delete-btn button {
    background-color: #b91c1c !important;
    color: #ffffff !important;
    border: 1px solid #991b1b !important;
}
div[data-testid="stSidebar"] div.delete-btn button:hover {
    background-color: #991b1b !important;
}
</style>
"""


@st.cache_resource(show_spinner="Initializing reranker...")
def get_reranker():
    try:
        return load_reranker(FLASHRANK_MODEL_NAME)
    except Exception:
        return None


@st.cache_resource
def get_shared_retriever(
    qdrant_url: str,
    qdrant_api_key: str,
    gemini_api_key: str,
    _cache_version: str = "v6-batch50-25s",
) -> QdrantHybridRetriever:
    return QdrantHybridRetriever(
        qdrant_url=qdrant_url,
        qdrant_api_key=qdrant_api_key,
        gemini_api_key=gemini_api_key,
        reranker=get_reranker(),
    )


_ENV_PATH = Path(__file__).resolve().parent / ".env"
_PLACEHOLDER_PREFIXES = ("your-", "https://your-cluster-id")


def _load_server_credential(key: str) -> str:
    """Resolve credential from environment, .env file, or st.secrets without touching UI state."""
    value = os.getenv(key, "").strip()
    if value and not value.startswith(_PLACEHOLDER_PREFIXES):
        return value

    # Re-read .env if st.secrets populated os.environ with template placeholder values.
    if _ENV_PATH.exists():
        env_val = str(dotenv_values(_ENV_PATH).get(key) or "").strip()
        if env_val and not env_val.startswith(_PLACEHOLDER_PREFIXES):
            os.environ[key] = env_val
            return env_val

    try:
        secret_val = str(st.secrets.get(key, "")).strip()
        if secret_val and not secret_val.startswith(_PLACEHOLDER_PREFIXES):
            return secret_val
    except Exception:
        pass

    return ""


def resolve_credential(key: str, override_state_key: str) -> str:
    """Resolve credential strictly on the backend: user override -> env/.env -> st.secrets."""
    user_override = str(st.session_state.get(override_state_key, "")).strip()
    if user_override:
        return user_override
    return _load_server_credential(key)


def init_session_state() -> None:
    load_dotenv(dotenv_path=_ENV_PATH, override=True)

    if "workspace_id" not in st.session_state:
        st.session_state.workspace_id = f"ws-{secrets.token_urlsafe(6)}"
    if "query_timestamps" not in st.session_state:
        st.session_state.query_timestamps = []
    if "startup_purged" not in st.session_state:
        st.session_state.startup_purged = False
    if "indexed_files" not in st.session_state:
        st.session_state.indexed_files = []
    if "chunk_count" not in st.session_state:
        st.session_state.chunk_count = 0
    if "messages" not in st.session_state:
        st.session_state.messages = []


def render_sources(
    sources: list[RetrievedChunk],
    msg_key: str,
    provider: str | None = None,
    timings_ms: dict[str, float] | None = None,
) -> None:
    with st.expander("View Retrieved Sources", expanded=False):
        meta_parts: list[str] = []
        if provider:
            meta_parts.append(f"Model: **{provider}**")
        if timings_ms:
            meta_parts.append(
                f"Latency: **{timings_ms.get('total_ms', 0.0):.1f} ms** "
                f"(Qdrant: {timings_ms.get('dense_ms', 0.0):.1f} ms | "
                f"BM25: {timings_ms.get('bm25_ms', 0.0):.1f} ms | "
                f"FlashRank: {timings_ms.get('rerank_ms', 0.0):.1f} ms)"
            )
        if meta_parts:
            st.caption(" | ".join(meta_parts))

        if not sources:
            st.info("No source passages were retrieved.")
            return

        for idx, item in enumerate(sources, start=1):
            chunk = item.chunk
            dense_str = f"{item.dense_score:.4f}" if item.dense_score is not None else "N/A"
            bm25_str = f"{item.bm25_score:.4f}" if item.bm25_score is not None else "N/A"

            st.markdown(
                f"**Source {idx}: `{chunk.filename}` — Page {chunk.page}**  \n"
                f"Rerank: `{item.rerank_score:.4f}` | "
                f"RRF: `{item.rrf_score:.4f}` | "
                f"Cosine: `{dense_str}` | "
                f"BM25: `{bm25_str}`"
            )
            st.text_area(
                label=f"Source {idx}",
                value=chunk.text,
                height=115,
                disabled=True,
                label_visibility="collapsed",
                key=f"src_{msg_key}_{idx}_{chunk.chunk_id}",
            )


def _get_active_retriever() -> QdrantHybridRetriever | None:
    q_url = resolve_credential("QDRANT_URL", "override_qdrant_url")
    q_key = resolve_credential("QDRANT_API_KEY", "override_qdrant_api_key")
    g_key = resolve_credential("GEMINI_API_KEY", "override_gemini_api_key")
    if not q_url or not g_key:
        return None
    return get_shared_retriever(q_url, q_key, g_key, _cache_version="v6-batch50-25s")


def _render_credential_inputs() -> None:
    """Render empty optional override inputs; server secrets are never bound to widget state."""
    st.text_input(
        "Qdrant Cloud URL",
        value="",
        key="override_qdrant_url",
        placeholder="Leave blank to use server configuration",
    )
    st.text_input(
        "Qdrant API Key",
        value="",
        key="override_qdrant_api_key",
        type="password",
        placeholder="Leave blank to use server key",
    )
    st.text_input(
        "Gemini API Key (Primary)",
        value="",
        key="override_gemini_api_key",
        type="password",
        placeholder="Leave blank to use server key",
    )
    st.text_input(
        "Groq API Key (Auto Fallback)",
        value="",
        key="override_groq_api_key",
        type="password",
        placeholder="Leave blank to use server key",
    )


def main() -> None:
    load_dotenv(dotenv_path=_ENV_PATH, override=True)
    init_session_state()
    get_reranker()

    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    st.title("DocVault — Private Document Search")
    st.markdown(
        '<p class="dv-subtitle">'
        "Workspace-isolated hybrid search with 24-hour retention and inline citations."
        "</p>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.subheader("Workspace")
        custom_ws = st.text_input(
            "Workspace Passcode / ID",
            value=st.session_state.workspace_id,
            help="Queries and indexes are scoped strictly to this Workspace ID (24h retention).",
        ).strip()
        if custom_ws:
            st.session_state.workspace_id = custom_ws

        quota_left = remaining_quota(st.session_state.query_timestamps)
        st.caption(f"Hourly query quota: {quota_left}/{MAX_QUESTIONS_PER_HOUR} remaining")

        st.divider()
        st.subheader("Credentials")

        creds_ready = bool(
            resolve_credential("GEMINI_API_KEY", "override_gemini_api_key")
            and resolve_credential("QDRANT_URL", "override_qdrant_url")
            and resolve_credential("QDRANT_API_KEY", "override_qdrant_api_key")
        )
        if creds_ready:
            st.success("Server Cloud Credentials Active (Hidden)")
            with st.expander("Use Your Own API Keys (Optional)", expanded=False):
                _render_credential_inputs()
        else:
            st.warning("Server credentials missing. Provide keys below.")
            with st.expander("Use Your Own API Keys (Optional)", expanded=True):
                _render_credential_inputs()

        st.divider()
        st.subheader("Documents")

        uploaded_files = st.file_uploader(
            f"Upload PDFs (max {MAX_FILES_PER_BATCH} per batch)",
            type=["pdf"],
            accept_multiple_files=True,
            help="Processed in memory only; files are never written to disk.",
        )

        if uploaded_files and len(uploaded_files) > MAX_FILES_PER_BATCH:
            st.error(f"Batch limit is {MAX_FILES_PER_BATCH} PDFs ({len(uploaded_files)} selected).")

        process_clicked = st.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files or len(uploaded_files) > MAX_FILES_PER_BATCH,
        )

        if process_clicked and uploaded_files:
            retriever = _get_active_retriever()
            if retriever is None:
                st.error("Qdrant URL and Gemini API Key are required before indexing.")
            else:
                try:
                    t0 = time.perf_counter()
                    file_items = read_uploaded_pdfs_in_memory(uploaded_files)
                    progress_bar = st.progress(0, text="Parsing PDFs...")

                    def _update_progress(done: int, total: int, fname: str) -> None:
                        pct = int((done / total) * 70)
                        progress_bar.progress(pct, text=f"Parsed {done}/{total}: {fname}")

                    chunks = process_pdfs_parallel(
                        file_items=file_items,
                        on_progress=_update_progress,
                    )
                    if not chunks:
                        progress_bar.empty()
                        st.warning("No extractable text found in uploaded PDFs.")
                    else:
                        progress_bar.progress(70, text="Embedding batches in parallel...")

                        def _update_embed_progress(batch_idx: int, total_batches: int) -> None:
                            pct = 70 + int((batch_idx / total_batches) * 25)
                            progress_bar.progress(
                                min(pct, 95),
                                text=f"Embedding batch {batch_idx}/{total_batches}...",
                            )

                        def _update_embed_status(msg: str) -> None:
                            progress_bar.progress(75, text=msg)

                        num_indexed = retriever.index_chunks(
                            chunks=chunks,
                            workspace_id=st.session_state.workspace_id,
                            on_embed_progress=_update_embed_progress,
                            on_embed_status=_update_embed_status,
                        )
                        progress_bar.progress(100, text="Done")
                        elapsed = time.perf_counter() - t0
                        st.session_state.indexed_files = [name for name, _ in file_items]
                        st.session_state.chunk_count = num_indexed
                        st.success(
                            f"Indexed {num_indexed} chunks from {len(file_items)} PDF(s) in {elapsed:.2f}s."
                        )
                except Exception as exc:
                    logger.error("Ingestion failed:\n%s", traceback.format_exc())
                    st.error(f"Ingestion error ({type(exc).__name__}): {repr(exc)}")

        st.divider()
        st.markdown('<div class="delete-btn">', unsafe_allow_html=True)
        delete_clicked = st.button(
            "Delete All My Documents",
            use_container_width=True,
            key="delete_all_my_docs",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if delete_clicked:
            retriever = _get_active_retriever()
            if retriever is None:
                st.error("Configure Qdrant URL and Gemini API Key first.")
            else:
                try:
                    retriever.delete_workspace_documents(st.session_state.workspace_id)
                    st.session_state.indexed_files = []
                    st.session_state.chunk_count = 0
                    st.success(f"Workspace `{st.session_state.workspace_id}` cleared.")
                except Exception as exc:
                    logger.error("Delete failed:\n%s", traceback.format_exc())
                    st.error(f"Delete failed ({type(exc).__name__}): {repr(exc)}")

        if st.session_state.chunk_count > 0:
            st.caption(
                f"Active index: {st.session_state.chunk_count} chunks in `{st.session_state.workspace_id}`"
            )

        if st.session_state.messages:
            if st.button("Clear Search History", use_container_width=True):
                st.session_state.messages = []
                st.rerun()

    if not st.session_state.startup_purged:
        try:
            retriever = _get_active_retriever()
            if retriever is not None:
                retriever.purge_expired_points()
        except Exception:
            pass
        st.session_state.startup_purged = True

    if not st.session_state.messages:
        st.info(
            "Upload PDFs in the sidebar and click **Process Documents**, then enter a query below."
        )

    for msg_idx, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "sources" in message:
                render_sources(
                    message["sources"],
                    msg_key=f"hist_{msg_idx}",
                    provider=message.get("provider"),
                    timings_ms=message.get("timings_ms"),
                )

    user_query = st.chat_input("Search documents in your workspace...")
    if user_query:
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"):
            st.markdown(user_query)

        with st.chat_message("assistant"):
            allowed, _, retry_secs, updated_ts = check_and_record_rate_limit(
                st.session_state.query_timestamps
            )
            if not allowed:
                st.session_state.query_timestamps = updated_ts
                limit_msg = (
                    f"Hourly limit reached ({MAX_QUESTIONS_PER_HOUR} queries/hour). "
                    f"Retry in {retry_secs // 60 + 1} minute(s)."
                )
                st.warning(limit_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": limit_msg, "sources": []}
                )
            else:
                retriever = _get_active_retriever()
                if retriever is None:
                    warn_msg = "Qdrant URL and Gemini API Key are required."
                    st.warning(warn_msg)
                    st.session_state.messages.append(
                        {"role": "assistant", "content": warn_msg, "sources": []}
                    )
                else:
                    try:
                        with st.spinner("Searching and reranking..."):
                            retrieved = retriever.retrieve(
                                query=user_query,
                                workspace_id=st.session_state.workspace_id,
                                top_k_dense=10,
                                top_k_bm25=10,
                                top_n_fusion=10,
                                top_k_rerank=4,
                            )

                        if not retrieved:
                            empty_msg = (
                                "No matching documents found in this workspace "
                                "(none uploaded or older than 24 hours)."
                            )
                            st.info(empty_msg)
                            st.session_state.messages.append(
                                {"role": "assistant", "content": empty_msg, "sources": []}
                            )
                        else:
                            st.session_state.query_timestamps = updated_ts
                            with st.spinner("Generating answer..."):
                                answer, provider_label = generate_grounded_answer(
                                    query=user_query,
                                    retrieved_chunks=retrieved,
                                    gemini_api_key=resolve_credential(
                                        "GEMINI_API_KEY", "override_gemini_api_key"
                                    ),
                                    groq_api_key=resolve_credential(
                                        "GROQ_API_KEY", "override_groq_api_key"
                                    ),
                                )

                            st.markdown(answer)
                            render_sources(
                                retrieved,
                                msg_key=f"hist_{len(st.session_state.messages)}",
                                provider=provider_label,
                                timings_ms=retriever.last_timings_ms,
                            )
                            st.session_state.messages.append(
                                {
                                    "role": "assistant",
                                    "content": answer,
                                    "sources": retrieved,
                                    "provider": provider_label,
                                    "timings_ms": dict(retriever.last_timings_ms),
                                }
                            )
                    except Exception as exc:
                        logger.error("Search failed:\n%s", traceback.format_exc())
                        err_msg = f"Search failed ({type(exc).__name__}): {repr(exc)}"
                        st.error(err_msg)
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": err_msg,
                                "sources": retrieved if "retrieved" in locals() else [],
                            }
                        )


if __name__ == "__main__":
    main()
