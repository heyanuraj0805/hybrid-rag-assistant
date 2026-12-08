"""In-memory parallel PDF ingestion, filename sanitization, and chunking via PyMuPDF."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from io import BytesIO
import re
from typing import BinaryIO, Callable

import pymupdf as fitz


CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200
MAX_FILES_PER_BATCH = 25

_WHITESPACE_RE = re.compile(r"\s+")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._ -]+")


@dataclass
class DocumentChunk:
    """Represents a single text chunk extracted from an in-memory PDF."""

    chunk_id: str
    text: str
    filename: str
    page: int  # 1-indexed page number
    chunk_index: int


def sanitize_filename(filename: str) -> str:
    """Sanitize an uploaded filename to prevent path traversal or unsafe characters."""
    # Strip both POSIX and Windows directory separators before sanitizing.
    base = filename.replace("\\", "/").split("/")[-1].strip()
    base = base.replace("..", "")
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip(" ._")
    if not cleaned:
        return "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:150]


def split_text_with_overlap(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Split text into chunks of up to `chunk_size` characters with `chunk_overlap` overlap."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = _WHITESPACE_RE.sub(" ", text).strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            split_pos = cleaned.rfind(" ", start + chunk_size // 2, end + 1)
            if split_pos != -1 and split_pos > start:
                end = split_pos

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        start = max(start + 1, end - chunk_overlap)

    return chunks


def extract_chunks_from_pdf(
    file_bytes: bytes,
    filename: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[DocumentChunk]:
    """Extract text strictly in-memory via BytesIO + PyMuPDF without writing to disk."""
    safe_name = sanitize_filename(filename)
    chunks: list[DocumentChunk] = []

    with BytesIO(file_bytes) as stream:
        with fitz.open(stream=stream, filetype="pdf") as doc:
            for page_idx in range(len(doc)):
                page_number = page_idx + 1
                page_text = doc[page_idx].get_text("text") or ""
                if not page_text.strip():
                    continue

                page_chunks = split_text_with_overlap(
                    page_text,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )
                for chunk_idx, chunk_text in enumerate(page_chunks):
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{safe_name}::p{page_number}::c{chunk_idx}",
                            text=chunk_text,
                            filename=safe_name,
                            page=page_number,
                            chunk_index=chunk_idx,
                        )
                    )

    return chunks


def read_uploaded_pdfs_in_memory(
    uploaded_files: list[BinaryIO],
    max_files: int = MAX_FILES_PER_BATCH,
) -> list[tuple[str, bytes]]:
    """Validate batch limit and read uploaded PDFs strictly into memory."""
    if len(uploaded_files) > max_files:
        raise ValueError(
            f"Upload limit exceeded: maximum {max_files} PDFs per batch "
            f"(received {len(uploaded_files)})."
        )

    items: list[tuple[str, bytes]] = []
    for uploaded_file in uploaded_files:
        uploaded_file.seek(0)
        file_bytes = uploaded_file.read()
        raw_name = getattr(uploaded_file, "name", "document.pdf")
        items.append((sanitize_filename(raw_name), file_bytes))
    return items


def process_pdfs_parallel(
    file_items: list[tuple[str, bytes]],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    max_workers: int = 8,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> list[DocumentChunk]:
    """Parse and chunk multiple in-memory PDFs concurrently with optional progress callback."""
    if len(file_items) > MAX_FILES_PER_BATCH:
        raise ValueError(
            f"Upload limit exceeded: maximum {MAX_FILES_PER_BATCH} PDFs per batch."
        )
    if not file_items:
        return []

    total = len(file_items)
    all_chunks: list[DocumentChunk] = []
    workers = min(max_workers, total)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_name = {
            executor.submit(
                extract_chunks_from_pdf,
                data,
                filename,
                chunk_size,
                chunk_overlap,
            ): filename
            for filename, data in file_items
        }
        completed = 0
        for future in as_completed(future_to_name):
            filename = future_to_name[future]
            all_chunks.extend(future.result())
            completed += 1
            if on_progress is not None:
                on_progress(completed, total, filename)

    return all_chunks
