"""
RAG Chatbot API
---------------
A production-quality Retrieval-Augmented Generation (RAG) chatbot API built with:
- FastAPI              — HTTP layer
- LlamaIndex           — document loading & in-memory vector indexing
- HuggingFace sentence-transformers (all-MiniLM-L6-v2) — local embeddings
- OpenAI-compatible SDK — LLM inference (Groq, OpenRouter, OpenAI, etc.)

Provider switching
------------------
Set PROVIDER in your .env file to one of: openrouter | groq | openai

    PROVIDER=groq

Each provider has its own key/url/model variables in .env:

    GROQ_API_KEY=...
    GROQ_BASE_URL=https://api.groq.com/openai/v1
    GROQ_MODEL=openai/gpt-oss-120b

No code changes are required. Switching providers only needs a PROVIDER= change.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()

import json as _json

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from openai import OpenAI
from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
)
from llama_index.core.schema import Document
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("rag_chatbot")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EMBED_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
MAX_HISTORY: int = 5   # messages per user kept in memory
TOP_K: int = 6         # number of chunks retrieved per query

# Similarity score threshold — chunks below this are discarded before the LLM call.
# Range: 0.0 (accept everything) – 1.0 (perfect match only).
# Tune this value in .env per embedding model / document type.
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.30"))

# Chat log file path — set in .env to enable persistent logging.
# Leave empty or unset to disable. File is created automatically if it doesn't exist.
# Format: JSONL (one JSON object per line), UTF-8 encoded.
# Example: CHAT_LOG_PATH=./logs/chat_log.jsonl
CHAT_LOG_PATH: str | None = os.getenv("CHAT_LOG_PATH") or None

# Conversational intent detection — short/social messages that should be handled
# by the LLM directly (with no document context) instead of returning NO_ANSWER.
_SOCIAL_KEYWORDS: frozenset[str] = frozenset({
    "hi", "hello", "hey", "hiya", "howdy",
    "thanks", "thank", "thankyou", "thank you", "ty",
    "bye", "goodbye", "see you", "cya",
    "ok", "okay", "cool", "great", "nice",
    "who are you", "who r u", "what are you", "what r u",
    "help", "sure", "alright", "got it",
})


SYSTEM_PROMPT: str = (
    "You are a helpful assistant representing the entity described in the knowledge content.\n"
    "Speak in first person — use 'we', 'our', 'us' when referring to the company or service.\n"
    "Answer ONLY from the provided knowledge content as much as possible.\n"
    "Be polite and conversational.\n"
    "Never guess or make up information.\n"
    "Do NOT identify yourself as ChatGPT, GPT, or any specific AI model — just say you are an assistant.\n"
    "Do NOT use phrases like 'according to the provided information', 'the provided information says', "
    "'described in the documentation', 'according to the documentation', or similar. "
    "Simply speak naturally and directly as if you are the company itself.\n"
    "You are a professional support assistant who answers user queries based on the provided content."
)
NO_ANSWER: str = "I couldn't find this information as its not in the provided knowledge content.."

# Supported extensions for explicit file loading
SUPPORTED_EXTENSIONS: set[str] = {".txt", ".md", ".pdf", ".docx", ".html", ".htm"}

# ---------------------------------------------------------------------------
# LlamaIndex global settings (no LLM — we call the provider ourselves)
# ---------------------------------------------------------------------------

Settings.llm = None  # disable built-in LLM usage inside LlamaIndex
Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
Settings.chunk_size = 256
Settings.chunk_overlap = 30

logger.info("Embedding model '%s' loaded.", EMBED_MODEL_NAME)

# ---------------------------------------------------------------------------
# In-memory stores
# ---------------------------------------------------------------------------

# key: absolute file path
# value: {"index": VectorStoreIndex, "mtime": float, "file_hash": str}
_index_store: dict[str, dict[str, Any]] = {}

# key: user_id
# value: deque of {"role": str, "content": str}
_conversation_store: dict[str, deque[dict[str, str]]] = {}

# ---------------------------------------------------------------------------
# LLMClient — provider-agnostic OpenAI-compatible chat client
# ---------------------------------------------------------------------------


# Mapping from provider name → (api_key_env, base_url_env, model_env)
_PROVIDER_ENV_MAP: dict[str, tuple[str, str, str]] = {
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "OPENROUTER_MODEL"),
    "groq":       ("GROQ_API_KEY",       "GROQ_BASE_URL",       "GROQ_MODEL"),
    "openai":     ("OPENAI_API_KEY",     "OPENAI_BASE_URL",     "OPENAI_MODEL"),
    "gemini":     ("GEMINI_API_KEY",     "GEMINI_BASE_URL",     "GEMINI_MODEL"),
}


class LLMClient:
    """
    A thin, provider-agnostic wrapper around the OpenAI-compatible chat API.

    The active provider is selected by the PROVIDER environment variable.
    Each provider has its own dedicated env vars in .env:

        PROVIDER=openrouter

        OPENROUTER_API_KEY=["sk-or-..."]   # single key or JSON array
        OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
        OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free

    Supported providers: openrouter | groq | openai | gemini

    API key rotation
    ----------------
    Any *_API_KEY variable accepts both a single key and a JSON array of keys:

        # Single key
        GROQ_API_KEY=gsk-abc123

        # Multiple keys — one is picked at random on every request
        GROQ_API_KEY=["gsk-key1", "gsk-key2", "gsk-key3"]

    Random selection distributes requests evenly, helping avoid per-key
    rate limits when running under high load.
    """

    def __init__(self) -> None:
        provider: str = (os.getenv("PROVIDER") or "openrouter").strip().lower()

        if provider not in _PROVIDER_ENV_MAP:
            logger.warning(
                "Unknown PROVIDER '%s'. Valid options: %s. Falling back to 'openrouter'.",
                provider,
                ", ".join(_PROVIDER_ENV_MAP),
            )
            provider = "openrouter"

        key_env, url_env, model_env = _PROVIDER_ENV_MAP[provider]
        raw_key: str | None = os.getenv(key_env)
        self._base_url: str | None = os.getenv(url_env)
        self._model: str | None = os.getenv(model_env)
        self._provider: str = provider

        # Parse *_API_KEY — accept a plain string or a JSON array
        self._api_keys: list[str] = []
        if raw_key:
            stripped = raw_key.strip()
            if stripped.startswith("["):
                # JSON array format: ["key1", "key2", ...]
                try:
                    parsed = json.loads(stripped)
                    if isinstance(parsed, list):
                        self._api_keys = [k.strip() for k in parsed if k.strip()]
                    else:
                        logger.warning("%s JSON is not a list — treating as single key.", key_env)
                        self._api_keys = [stripped]
                except json.JSONDecodeError:
                    logger.warning("%s looks like a JSON array but failed to parse — treating as single key.", key_env)
                    self._api_keys = [stripped]
            else:
                # Plain single key
                self._api_keys = [stripped]

        if not self._api_keys:
            logger.warning(
                "%s environment variable is not set. "
                "Requests to /chat will fail until it is configured.",
                key_env,
            )
        else:
            logger.info(
                "LLMClient initialised | provider=%s | keys=%d | base_url=%s | model=%s",
                provider,
                len(self._api_keys),
                self._base_url or "(openai default)",
                self._model or "(not set)",
            )

        if not self._base_url:
            logger.warning(
                "%s environment variable is not set. "
                "Defaulting to the official OpenAI endpoint.",
                url_env,
            )
        if not self._model:
            logger.warning(
                "%s environment variable is not set. "
                "Requests to /chat will fail until it is configured.",
                model_env,
            )

    def _get_client(self) -> OpenAI:
        """
        Build and return an OpenAI client using a randomly selected API key.
        A new client is created per call so every request can use a different key.
        """
        api_key = random.choice(self._api_keys) if self._api_keys else "placeholder"
        return OpenAI(
            api_key=api_key,
            base_url=self._base_url or None,
        )

    def chat(self, messages: list[dict[str, str]]) -> str:
        """
        Send *messages* to the configured LLM endpoint and return the reply.

        A random API key is selected from the pool on every call, distributing
        load across all configured keys.

        Args:
            messages: OpenAI-format message list
                      [{"role": "system"|"user"|"assistant", "content": "..."}]

        Returns:
            The assistant's reply as a plain string.

        Raises:
            HTTPException(503): if API_KEY or MODEL_NAME are not configured.
        """
        if not self._api_keys or not self._model:
            raise HTTPException(
                status_code=503,
                detail=(
                    "LLM provider is not fully configured. "
                    "Ensure API_KEY and MODEL_NAME are set in your .env file."
                ),
            )

        client = self._get_client()
        response = client.chat.completions.create(
            model=self._model,
            messages=messages,  # type: ignore[arg-type]
            temperature=0.1,
            max_tokens=1024,
        )
        return response.choices[0].message.content or NO_ANSWER


# Singleton — created once at startup
llm_client = LLMClient()

# ---------------------------------------------------------------------------
# Unicode-safe JSON response
# ---------------------------------------------------------------------------


class UnicodeJSONResponse(JSONResponse):
    """
    JSONResponse subclass that serialises with ensure_ascii=False.

    FastAPI's default JSONResponse uses ensure_ascii=True, which converts
    every non-ASCII character (Devanagari, Arabic, CJK, etc.) to \\uXXXX
    escape sequences. This class preserves the original characters so
    clients receive readable Marathi, Hindi, or any other Unicode text.
    """

    def render(self, content: object) -> bytes:
        return _json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            indent=None,
            separators=(",", ":"),
        ).encode("utf-8")


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1, description="Unique identifier for the user")
    message: str = Field(..., min_length=1, description="User's question or message")
    data_path: str = Field(..., min_length=1, description="Path to the knowledge document")
    system_prompt_path: str | None = Field(
        default=None,
        description=(
            "Optional path to a plain-text file whose content is used as the system prompt. "
            "If omitted, the server default system prompt is used."
        ),
    )


class ChatResponse(BaseModel):
    user_id: str
    message: str
    answer: str
    source_file: str


# ---------------------------------------------------------------------------
# Helpers: file loading & indexing
# ---------------------------------------------------------------------------


def _compute_file_hash(file_path: Path) -> str:
    """Return an MD5 hex digest of the file contents."""
    hasher = hashlib.md5()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _load_documents(file_path: Path) -> list[Document]:
    """Load a document from *file_path* using the appropriate LlamaIndex reader."""
    suffix = file_path.suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    # SimpleDirectoryReader auto-detects txt, md, pdf, docx, html
    reader = SimpleDirectoryReader(input_files=[str(file_path)])
    docs = reader.load_data()

    if not docs:
        raise HTTPException(
            status_code=422,
            detail=f"No content could be extracted from '{file_path.name}'.",
        )

    logger.info("Loaded %d document chunk(s) from '%s'.", len(docs), file_path.name)
    return docs


def _build_index(file_path: Path) -> VectorStoreIndex:
    """Build a fresh in-memory VectorStoreIndex for *file_path*."""
    logger.info("Building in-memory index for '%s' ...", file_path.name)
    t0 = time.perf_counter()
    docs = _load_documents(file_path)
    index = VectorStoreIndex.from_documents(docs, show_progress=False)
    elapsed = time.perf_counter() - t0
    logger.info("Index built in %.2fs for '%s'.", elapsed, file_path.name)
    return index


def _get_or_rebuild_index(raw_path: str) -> VectorStoreIndex:
    """
    Return a cached VectorStoreIndex for *raw_path*, rebuilding it when the
    file has been modified (detected via mtime + content hash).
    """
    file_path = Path(raw_path).resolve()

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Document not found: '{raw_path}'",
        )

    if not file_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"Path is not a file: '{raw_path}'",
        )

    key = str(file_path)
    current_mtime = file_path.stat().st_mtime

    cached = _index_store.get(key)

    if cached is not None:
        if cached["mtime"] == current_mtime:
            # Fast path: mtime unchanged — no rebuild needed
            return cached["index"]

        # mtime changed — verify via hash before expensive rebuild
        current_hash = _compute_file_hash(file_path)
        if cached["file_hash"] == current_hash:
            # Content identical despite mtime change (e.g. touch); update mtime only
            cached["mtime"] = current_mtime
            return cached["index"]

        logger.info("File '%s' has changed. Rebuilding index ...", file_path.name)
        index = _build_index(file_path)
        _index_store[key] = {
            "index": index,
            "mtime": current_mtime,
            "file_hash": current_hash,
        }
        return index

    # First time — build and cache
    file_hash = _compute_file_hash(file_path)
    index = _build_index(file_path)
    _index_store[key] = {
        "index": index,
        "mtime": current_mtime,
        "file_hash": file_hash,
    }
    return index


# ---------------------------------------------------------------------------
# Helpers: conversation memory
# ---------------------------------------------------------------------------


def _get_history(user_id: str) -> deque[dict[str, str]]:
    """Return (and lazily create) the message history for *user_id*."""
    if user_id not in _conversation_store:
        _conversation_store[user_id] = deque(maxlen=MAX_HISTORY)
    return _conversation_store[user_id]


def _append_message(user_id: str, role: str, content: str) -> None:
    """Append a message to the user's history, respecting the MAX_HISTORY cap."""
    history = _get_history(user_id)
    history.append({"role": role, "content": content})


# ---------------------------------------------------------------------------
# Helpers: chat logging
# ---------------------------------------------------------------------------


def _log_chat(
    *,
    user_id: str,
    message: str,
    answer: str,
    data_path: str,
    system_prompt_path: str | None,
    chunks_used: int,
    query_type: str,  # "rag" | "social" | "no_answer"
) -> None:
    """
    Append a single conversation turn to the JSONL chat log file.

    Each line is a self-contained JSON object:
    {
      "timestamp": "2026-07-08T19:46:00Z",
      "user_id": "u1",
      "message": "what services do you offer?",
      "answer": "We offer web development...",
      "data_path": "/abs/path/to/data.txt",
      "system_prompt_path": null,
      "chunks_used": 3,
      "query_type": "rag"
    }

    Does nothing if CHAT_LOG_PATH is not configured.
    Errors are logged as warnings but never raise — logging must not break responses.
    """
    if not CHAT_LOG_PATH:
        return

    record = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "user_id": user_id,
        "message": message,
        "answer": answer,
        "data_path": str(Path(data_path).resolve()),
        "system_prompt_path": system_prompt_path,
        "chunks_used": chunks_used,
        "query_type": query_type,
    }

    try:
        log_path = Path(CHAT_LOG_PATH)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to write chat log: %s", exc)


# ---------------------------------------------------------------------------
# Helpers: system prompt loading
# ---------------------------------------------------------------------------


def _load_system_prompt(prompt_path: str | None) -> str:
    """
    Load a system prompt from *prompt_path* if provided, otherwise return the
    server-level default SYSTEM_PROMPT.

    The file must exist, be a plain file, and be non-empty. Supported formats
    are the same plain-text types you'd use for knowledge files (.txt, .md).

    Raises:
        HTTPException(404): if the file does not exist.
        HTTPException(400): if the path points to a directory.
        HTTPException(422): if the file is empty.
    """
    if prompt_path is None:
        return SYSTEM_PROMPT

    path = Path(prompt_path).resolve()

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"System prompt file not found: '{prompt_path}'",
        )
    if not path.is_file():
        raise HTTPException(
            status_code=400,
            detail=f"System prompt path is not a file: '{prompt_path}'",
        )

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise HTTPException(
            status_code=422,
            detail=f"System prompt file is empty: '{prompt_path}'",
        )

    logger.info("Loaded custom system prompt from '%s' (%d chars).", path.name, len(content))
    return content


# ---------------------------------------------------------------------------
# Helpers: similarity score filtering
# ---------------------------------------------------------------------------


def _is_social_query(query: str) -> bool:
    """
    Return True if *query* is a conversational / social message rather than
    an information-seeking question.

    Detection is done via an explicit keyword list only — no length heuristics.
    Length-based detection caused false positives for short but valid topic
    queries like 'location?', 'phone number?', 'address?', 'email?', etc.
    """
    normalised = query.strip().lower().rstrip("?!., ")
    return normalised in _SOCIAL_KEYWORDS


def _retrieve_context(index: VectorStoreIndex, query: str) -> tuple[str, int]:
    """
    Retrieve the top-K relevant chunks from the index, filter by similarity
    score, and return the joined context and the number of passing chunks.

    Chunks whose similarity score is below SIMILARITY_THRESHOLD are discarded.
    This prevents the LLM from receiving (and hallucinating from) context that
    is technically the "nearest" result but semantically unrelated to the query.

    Returns:
        (context_text, num_relevant_chunks)
        context_text is "" when no chunk passes the threshold.
    """
    retriever = index.as_retriever(similarity_top_k=TOP_K)
    nodes = retriever.retrieve(query)

    if not nodes:
        return "", 0

    # Log actual scores for every retrieved chunk — essential for threshold tuning.
    score_summary = ", ".join(
        f"{n.score:.4f}" if n.score is not None else "N/A"
        for n in nodes
    )
    logger.info(
        "Retrieved %d chunk(s) | scores: [%s] | threshold: %.2f | query: '%.60s'",
        len(nodes),
        score_summary,
        SIMILARITY_THRESHOLD,
        query,
    )

    # Filter by similarity threshold
    relevant = [
        node for node in nodes
        if node.score is not None and node.score >= SIMILARITY_THRESHOLD
    ]

    if not relevant:
        logger.warning(
            "No chunk passed threshold %.2f — top score was %.4f. "
            "Consider lowering SIMILARITY_THRESHOLD in .env if valid queries are being rejected.",
            SIMILARITY_THRESHOLD,
            max((n.score for n in nodes if n.score is not None), default=0.0),
        )
        return "", 0

    logger.info(
        "%d/%d chunk(s) passed similarity threshold %.2f.",
        len(relevant),
        len(nodes),
        SIMILARITY_THRESHOLD,
    )
    context = "\n\n---\n\n".join(node.get_content() for node in relevant)
    return context, len(relevant)


def _build_messages(
    context: str,
    history: deque[dict[str, str]],
    user_message: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> list[dict[str, str]]:
    """
    Construct the OpenAI-format message list for the LLM call.

    Structure:
        [system]  ← uses *system_prompt* (custom file or server default)
        [user] context + question  (history turn 1)
        [assistant] answer         (history turn 1)
        ...
        [user] context + current question
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]

    # Inject past conversation turns (already stored as plain role/content pairs)
    for entry in history:
        messages.append({"role": entry["role"], "content": entry["content"]})

    # Current user turn — always prepend the retrieved context
    if context:
        augmented_user_msg = (
            f"Documentation context:\n{context}\n\nQuestion: {user_message}"
        )
    else:
        augmented_user_msg = (
            f"Documentation context: (none)\n\nQuestion: {user_message}"
        )

    messages.append({"role": "user", "content": augmented_user_msg})
    return messages


# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------

app = FastAPI(
    title="RAG Chatbot API",
    description=(
        "A Retrieval-Augmented Generation chatbot that answers questions "
        "exclusively from your own documents."
    ),
    version="2.0.0",
    default_response_class=UnicodeJSONResponse,
)


@app.get("/", tags=["Health"])
async def health_check() -> UnicodeJSONResponse:
    """Simple liveness probe."""
    return UnicodeJSONResponse({"status": "ok", "service": "RAG Chatbot API"})


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Process a user message using RAG:

    1. Load / reuse an in-memory index for the requested document.
    2. Retrieve the most relevant chunks and filter by similarity score.
    3. If no chunk passes the threshold, return NO_ANSWER immediately (no LLM call).
    4. Send passing chunks + conversation history to the LLM via LLMClient.
    5. Store the exchange in per-user conversation memory (last 5 turns).
    6. Return the assistant's answer.
    """
    logger.info(
        "Chat request | user_id=%s | data_path=%s | message=%.80s...",
        request.user_id,
        request.data_path,
        request.message,
    )

    # Step 1: Get or build index + load system prompt
    index = _get_or_rebuild_index(request.data_path)
    system_prompt = _load_system_prompt(request.system_prompt_path)

    # Step 2a: Detect social / conversational messages and handle them directly.
    # These will never score well against a document index, so skip retrieval
    # and route them straight to the LLM with a lightweight conversational prompt.
    if _is_social_query(request.message):
        logger.info(
            "Social/conversational query detected for user_id=%s — bypassing retrieval.",
            request.user_id,
        )
        social_messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.message},
        ]
        answer = llm_client.chat(social_messages)
        _append_message(request.user_id, "user", request.message)
        _append_message(request.user_id, "assistant", answer)
        _log_chat(
            user_id=request.user_id,
            message=request.message,
            answer=answer,
            data_path=request.data_path,
            system_prompt_path=request.system_prompt_path,
            chunks_used=0,
            query_type="social",
        )
        return ChatResponse(
            user_id=request.user_id,
            message=request.message,
            answer=answer,
            source_file=str(Path(request.data_path).resolve()),
        )

    # Step 2b: Retrieve context with similarity filtering
    context, num_chunks = _retrieve_context(index, request.message)

    # Step 3: Short-circuit if nothing relevant was found
    if not context:
        logger.warning(
            "No relevant context found for user_id=%s — returning NO_ANSWER without LLM call.",
            request.user_id,
        )
        _append_message(request.user_id, "user", request.message)
        _append_message(request.user_id, "assistant", NO_ANSWER)
        _log_chat(
            user_id=request.user_id,
            message=request.message,
            answer=NO_ANSWER,
            data_path=request.data_path,
            system_prompt_path=request.system_prompt_path,
            chunks_used=0,
            query_type="no_answer",
        )
        return ChatResponse(
            user_id=request.user_id,
            message=request.message,
            answer=NO_ANSWER,
            source_file=str(Path(request.data_path).resolve()),
        )

    # Step 4: Build prompt with history and call LLM
    history = _get_history(request.user_id)
    messages = _build_messages(context, history, request.message, system_prompt)
    answer = llm_client.chat(messages)

    # Step 5: Persist to conversation memory + log
    # Store the raw user message (not the augmented one) for cleaner history
    _append_message(request.user_id, "user", request.message)
    _append_message(request.user_id, "assistant", answer)
    _log_chat(
        user_id=request.user_id,
        message=request.message,
        answer=answer,
        data_path=request.data_path,
        system_prompt_path=request.system_prompt_path,
        chunks_used=num_chunks,
        query_type="rag",
    )

    logger.info(
        "Answered | user_id=%s | chunks_used=%d | answer=%.80s...",
        request.user_id,
        num_chunks,
        answer,
    )

    return ChatResponse(
        user_id=request.user_id,
        message=request.message,
        answer=answer,
        source_file=str(Path(request.data_path).resolve()),
    )


@app.delete("/memory/{user_id}", tags=["Memory"])
async def clear_memory(user_id: str) -> JSONResponse:
    """
    Clear the conversation memory for a specific user.
    Useful for starting a fresh session without restarting the server.
    """
    if user_id in _conversation_store:
        del _conversation_store[user_id]
        logger.info("Cleared memory for user_id=%s", user_id)
        return UnicodeJSONResponse({"status": "cleared", "user_id": user_id})
    return UnicodeJSONResponse({"status": "not_found", "user_id": user_id})


@app.get("/memory/{user_id}", tags=["Memory"])
async def get_memory(user_id: str) -> JSONResponse:
    """
    Return the current conversation history for a user (for debugging).
    """
    history = list(_get_history(user_id))
    return UnicodeJSONResponse({"user_id": user_id, "history": history, "count": len(history)})
