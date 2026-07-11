# RAG Chatbot API

A **production-quality Retrieval-Augmented Generation (RAG) chatbot API** built with Python, FastAPI, LlamaIndex, and Groq.

The chatbot answers questions **exclusively from your own documents** — it never guesses or uses outside knowledge.

---

## Tech Stack

| Layer | Technology |
|---|---|
| HTTP API | [FastAPI](https://fastapi.tiangolo.com/) |
| Document Loading & Indexing | [LlamaIndex](https://www.llamaindex.ai/) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, via HuggingFace) |
| Vector Store | In-memory `VectorStoreIndex` (no database) |
| LLM | [Groq API](https://console.groq.com/) — `llama3-8b-8192` |
| Conversation Memory | Python `dict` + `deque` (in-process, no DB) |

---

## Features

- **POST `/chat`** — RAG-powered Q&A
- **Automatic index caching** — the index is built once per file and reused
- **Automatic index rebuild** — detected via `mtime` + MD5 hash when the file changes
- **Conversation memory** — last 5 messages per user, stored in Python memory
- **Strict grounding** — answers only from retrieved document context; responds with a fixed refusal if information is not found
- **Supported document types**: `.txt`, `.md`, `.pdf`, `.docx`, `.html`
- **Bonus endpoints**: `GET /memory/{user_id}`, `DELETE /memory/{user_id}`

---

## Prerequisites

- Python 3.13+
- A [Groq API key](https://console.groq.com/) (free tier available)

---

## Setup

### 1. Clone / place the project files

```
testai/
├── main.py
├── requirements.txt
├── README.md
└── knowledge/
    └── data.txt      # your knowledge document
```

### 2. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** The first install will download the `all-MiniLM-L6-v2` embedding model (~90 MB). This happens once and is cached by HuggingFace.

### 4. Set your Groq API key

```bash
export GROQ_API_KEY="gsk_YOUR_KEY_HERE"
```

Or create a `.env` file and source it:

```bash
echo 'export GROQ_API_KEY="gsk_YOUR_KEY_HERE"' >> .env
source .env
```

### 5. Add your knowledge document

Place your document at the path you'll pass in the API request, e.g.:

```bash
mkdir -p knowledge
echo "This is my product documentation..." > knowledge/data.txt
```

### 6. Start the server

```bash
uvicorn main:app --reload
```

The API will be available at `http://localhost:8000`.

---

## API Reference

### `POST /chat`

Send a message and get a grounded answer from your document.

**Request body:**

```json
{
    "user_id": "user123",
    "message": "How can I reset my password?",
    "data_path": "./knowledge/data.txt"
}
```

| Field | Type | Description |
|---|---|---|
| `user_id` | string | Unique identifier for the user (used for memory) |
| `message` | string | The user's question |
| `data_path` | string | Path to the knowledge document (relative or absolute) |

**Response:**

```json
{
    "user_id": "user123",
    "message": "How can I reset my password?",
    "answer": "To reset your password, go to Settings > Security > Reset Password.",
    "source_file": "/absolute/path/to/knowledge/data.txt"
}
```

If the answer is not in the document:

```json
{
    "answer": "I couldn't find this information in the provided documentation."
}
```

---

### `GET /memory/{user_id}`

Inspect the conversation history for a user.

**Response:**

```json
{
    "user_id": "user123",
    "history": [
        {"role": "user", "content": "How do I reset my password?"},
        {"role": "assistant", "content": "To reset your password..."}
    ],
    "count": 2
}
```

---

### `DELETE /memory/{user_id}`

Clear the conversation memory for a user (start a fresh session).

**Response:**

```json
{
    "status": "cleared",
    "user_id": "user123"
}
```

---

### `GET /`

Health check endpoint.

**Response:**

```json
{
    "status": "ok",
    "service": "RAG Chatbot API"
}
```

---

## Interactive Docs

Once the server is running, visit:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## Conversation Memory

- **Per-user**: each `user_id` has its own independent history
- **Last 5 messages**: older messages are automatically evicted (uses Python `deque(maxlen=5)`)
- **In-memory only**: memory resets when the server restarts — no database, no files
- **Structure**: alternating `user` / `assistant` pairs

---

## Index Caching & Rebuild Logic

```
First request for a file
    → load document → build VectorStoreIndex → cache {index, mtime, hash}

Subsequent requests (mtime unchanged)
    → return cached index immediately  [fast path]

File modified (mtime changed, hash differs)
    → rebuild index → update cache  [rebuild path]

File touched (mtime changed, hash same)
    → update cached mtime only  [no rebuild needed]
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Your Groq API key from console.groq.com |

---

## Example curl

```bash
curl -s -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "alice",
    "message": "What are the system requirements?",
    "data_path": "./knowledge/data.txt"
  }' | python3 -m json.tool
```

---

## Project Structure

```
testai/
├── main.py           # FastAPI application (single file)
├── requirements.txt  # Pinned Python dependencies
├── README.md         # This file
└── knowledge/        # Place your documents here
    └── data.txt
```

---

## License

MIT
