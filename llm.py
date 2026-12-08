"""Resilient LLM client: Gemini (gemini-2.5-flash) primary with automatic Groq fallback & rate limiting."""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Sequence

from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import OpenAI

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=True)

from retriever import RetrievedChunk


PRIMARY_GEMINI_MODEL = "gemini-2.5-flash"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_FALLBACK_MODEL = "llama-3.3-70b-versatile"
MAX_QUESTIONS_PER_HOUR = 20
RATE_LIMIT_WINDOW_SECONDS = 3600

FALLBACK_ANSWER = "I don't know based on the provided documents."

SYSTEM_PROMPT = (
    "You are a precise, helpful knowledge assistant. "
    "Answer the user's question strictly using ONLY the retrieved context provided below.\n\n"
    "Rules:\n"
    "1. Every factual statement in your answer MUST include an inline citation in the exact format "
    "[Filename, Page X] (for example: [manual.pdf, Page 4]).\n"
    "2. Do NOT use any outside knowledge, assumptions, or information not explicitly stated in the context.\n"
    f"3. If the provided context does not contain enough information to answer the question, "
    f'reply with exactly: "{FALLBACK_ANSWER}"\n'
    "4. Keep the answer clear, concise, and faithful to the sources."
)


def _read_secret(key: str) -> str:
    """Safely read a secret from st.secrets when running inside Streamlit."""
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def get_api_key(key_name: str) -> str:
    """Resolve an API key from environment variables or Streamlit secrets."""
    val = os.getenv(key_name, "").strip()
    if val:
        return val
    return _read_secret(key_name)


def check_and_record_rate_limit(
    timestamps: list[float],
    max_requests: int = MAX_QUESTIONS_PER_HOUR,
    window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    now_ts: float | None = None,
) -> tuple[bool, int, int, list[float]]:
    """Enforce a sliding-window per-session rate limit.

    Returns (allowed, remaining_after_call, retry_after_seconds, pruned_timestamps).
    """
    current = now_ts if now_ts is not None else time.time()
    cutoff = current - window_seconds
    active = [ts for ts in timestamps if ts > cutoff]

    if len(active) >= max_requests:
        oldest = min(active)
        retry_after = max(1, int(window_seconds - (current - oldest)))
        return False, 0, retry_after, active

    active.append(current)
    remaining = max(0, max_requests - len(active))
    return True, remaining, 0, active


def remaining_quota(
    timestamps: list[float],
    max_requests: int = MAX_QUESTIONS_PER_HOUR,
    window_seconds: int = RATE_LIMIT_WINDOW_SECONDS,
    now_ts: float | None = None,
) -> int:
    """Return remaining questions allowed in the current sliding hour window."""
    current = now_ts if now_ts is not None else time.time()
    cutoff = current - window_seconds
    active_count = sum(1 for ts in timestamps if ts > cutoff)
    return max(0, max_requests - active_count)


def format_context(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks into clearly labeled context blocks with filename and page."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        chunk = item.chunk
        blocks.append(
            f"[Source {idx} | File: {chunk.filename} | Page: {chunk.page}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


def _build_user_prompt(query: str, retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    context_str = format_context(retrieved_chunks)
    return (
        f"Retrieved Context:\n{context_str}\n\n"
        f"Question: {query}\n\n"
        "Answer using ONLY the Retrieved Context above, citing sources as [Filename, Page X]."
    )


def _call_gemini(prompt: str, api_key: str, model_name: str = PRIMARY_GEMINI_MODEL) -> str:
    client = genai.Client(api_key=api_key)
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            return (response.text or "").strip()
        except Exception as exc:
            last_exc = exc
            # Brief backoff absorbs transient Gemini 503 demand spikes before tripping Groq fallback.
            if "503" in str(exc) and attempt == 0:
                time.sleep(1.5)
                continue
            raise
    if last_exc is not None:
        raise last_exc
    return ""


def _call_groq(
    prompt: str,
    api_key: str,
    model_name: str = GROQ_FALLBACK_MODEL,
) -> str:
    client = OpenAI(api_key=api_key, base_url=GROQ_BASE_URL, timeout=60.0)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return (response.choices[0].message.content or "").strip()


def generate_grounded_answer(
    query: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
    gemini_model: str = PRIMARY_GEMINI_MODEL,
    groq_model: str = GROQ_FALLBACK_MODEL,
) -> tuple[str, str]:
    """Generate a grounded answer via Gemini, automatically falling back to Groq on error.

    Returns (answer_text, provider_used_label).
    """
    if not retrieved_chunks:
        return FALLBACK_ANSWER, "None (no retrieved context)"

    resolved_gemini_key = (gemini_api_key or get_api_key("GEMINI_API_KEY")).strip()
    resolved_groq_key = (groq_api_key or get_api_key("GROQ_API_KEY")).strip()
    prompt = _build_user_prompt(query, retrieved_chunks)

    gemini_error: Exception | None = None
    if resolved_gemini_key:
        try:
            answer = _call_gemini(prompt, api_key=resolved_gemini_key, model_name=gemini_model)
            return (answer or FALLBACK_ANSWER), f"Gemini ({gemini_model})"
        except Exception as exc:
            gemini_error = exc

    if resolved_groq_key:
        try:
            answer = _call_groq(prompt, api_key=resolved_groq_key, model_name=groq_model)
            label = (
                f"Groq Fallback ({groq_model})"
                if gemini_error is not None
                else f"Groq ({groq_model})"
            )
            return (answer or FALLBACK_ANSWER), label
        except Exception as groq_exc:
            if gemini_error is not None:
                raise RuntimeError(
                    f"Primary Gemini failed ({gemini_error}); Groq fallback also failed ({groq_exc})."
                )
            raise RuntimeError(f"Groq API error: {groq_exc}")

    if gemini_error is not None:
        raise RuntimeError(
            f"Gemini failed ({gemini_error}) and no GROQ_API_KEY is configured for fallback."
        )

    raise ValueError(
        "Missing LLM credentials. Provide GEMINI_API_KEY (and optionally GROQ_API_KEY for fallback)."
    )
