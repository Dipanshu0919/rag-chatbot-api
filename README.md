# RAG Chatbot API

> **Note:** This project was built entirely with the assistance of AI.

A **production-quality, highly configurable Retrieval-Augmented Generation (RAG) API** built with Python, FastAPI, and LlamaIndex. It allows you to chat with your own documents while seamlessly handling conversational queries, multi-provider LLMs, and API key rotation.

The chatbot answers questions **exclusively from your own documents** — it never guesses or uses outside knowledge.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| HTTP API | [FastAPI](https://fastapi.tiangolo.com/) |
| Document Loading & Indexing | [LlamaIndex](https://www.llamaindex.ai/) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, via HuggingFace) |
| Vector Store | In-memory `VectorStoreIndex` (no database) |
| LLM | Provider-Agnostic (Groq, OpenRouter, OpenAI, etc.) |
| Conversation Memory | Python `dict` + `deque` (in-process, no DB) |

---

## 🌟 Features

- **Provider-Agnostic LLM (`LLMClient`):** Works out of the box with Groq, OpenRouter, OpenAI, or any OpenAI-compatible endpoint. No hardcoded SDKs!
- **API Key Rotation:** Supports multiple API keys in a JSON array to automatically distribute load and avoid per-key rate limits.
- **Local Embeddings:** Uses HuggingFace locally to build the vector index. This saves API costs and ensures your data stays private during the embedding phase.
- **Conversational Routing:** Automatically detects greetings and social queries (e.g., "hi", "who are you") and bypasses the RAG retrieval step to provide natural responses without hallucinating.
- **Custom System Prompts:** Dynamically load a unique system prompt per API request via `system_prompt_path`, enabling multi-tenant or multi-persona configurations.
- **Unicode Support (`UnicodeJSONResponse`):** Returns proper Unicode characters (e.g., Hindi, Marathi, emojis) without ugly `\uXXXX` escapes.
- **Strict Grounding:** Answers only from retrieved document context; responds with a fixed refusal if information is not found.
- **Similarity Threshold Filtering:** Discards irrelevant chunks before they reach the LLM, preventing hallucinations on off-topic questions.
- **Chat Logging:** Automatically logs all interactions (queries, responses, chunk usage, and query types) to a JSONL file for easy analysis or future fine-tuning.
- **Supported document types**: `.txt`, `.md`, `.pdf`, `.docx`, `.html`

---

## 🧠 Index Caching & Rebuild Logic

```text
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

## 💬 Conversation Memory

- **Per-user**: each `user_id` has its own independent history
- **Last 5 messages**: older messages are automatically evicted (uses Python `deque(maxlen=5)`)
- **In-memory only**: memory resets when the server restarts — no database, no files
- **Structure**: alternating `user` / `assistant` pairs

---

## 📝 Chat Logging System

The API automatically records every conversation turn (if `CHAT_LOG_PATH` is set in your `.env`). Logs are written in **JSON Lines (JSONL)** format, making them easy to parse, filter, and use for fine-tuning future models.

Each log entry includes metadata about how the query was handled:
```json
{
  "timestamp": "2026-07-08T19:46:00Z",
  "user_id": "user123",
  "message": "location?",
  "answer": "Our office is located at...",
  "data_path": "/absolute/path/to/data.txt",
  "system_prompt_path": null,
  "chunks_used": 6,
  "query_type": "rag"
}
```

**`query_type` categories:**
- `"rag"`: The query was successfully answered using the knowledge document.
- `"social"`: A greeting or conversational query (e.g., "hi", "thanks") that bypassed retrieval.
- `"no_answer"`: No relevant chunks met the similarity threshold, so the API returned the strict refusal message.

---

## 🚀 Setup & Installation

We provide a smart `setup.sh` script that automatically creates a virtual environment, checks for the fast `uv` package manager, and installs the **CPU-only version of PyTorch** (saving you a massive ~2.5GB CUDA download).

### 1. Run the Setup Script
```bash
bash setup.sh
```

### 2. Configure Environment
Copy the example environment file:
```bash
cp .env.example .env
```
Edit `.env` to configure your keys and thresholds:
```env
# Single key or JSON array of multiple keys for rotation
API_KEY=["your_key_1", "your_key_2"]
BASE_URL=https://api.groq.com/openai/v1
MODEL_NAME=openai/gpt-oss-120b

# Adjust similarity threshold (0.0 - 1.0)
SIMILARITY_THRESHOLD=0.10

# Path to save chat logs (JSONL format)
CHAT_LOG_PATH=./logs/chat_log.jsonl
```

### 3. Start the Server
Activate the environment and run the FastAPI server:
```bash
source venv/bin/activate
uvicorn main:app --reload
```
The API will be available at `http://localhost:8000`.

---

## 🎮 Interactive Tester

You can quickly test the chatbot in your terminal using the included `run.py` script:
```bash
python run.py
```
This script runs an interactive loop that sends your messages to the `/chat` endpoint and prints the assistant's responses.

---

## 📖 API Reference

### `POST /chat`

Send a message and get a grounded answer from your document.

**Request Body:**
```json
{
    "user_id": "user123",
    "message": "What services do you offer?",
    "data_path": "./knowledge/data.txt",
    "system_prompt_path": "./knowledge/prompt.txt"
}
```

| Field | Type | Description |
|---|---|---|
| `user_id` | string | Unique identifier for the user (used for memory) |
| `message` | string | The user's question |
| `data_path` | string | Path to the knowledge document (relative or absolute) |
| `system_prompt_path` | string | *(Optional)* Path to a custom system prompt file |

**Response:**
```json
{
    "user_id": "user123",
    "message": "What services do you offer?",
    "answer": "We offer web design, digital marketing, and ERP solutions.",
    "source_file": "/absolute/path/to/knowledge/data.txt"
}
```

If the answer is not in the document:
```json
{
    "user_id": "user123",
    "message": "...",
    "answer": "I couldn't find this information in the provided knowledge content.",
    "source_file": "/absolute/path/to/knowledge/data.txt"
}
```

---

## 🌐 Interactive Docs

Once the server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

---

## 📂 Project Structure

```
testai/
├── main.py           # FastAPI application & LLMClient logic
├── requirements.txt  # Pinned Python dependencies
├── README.md         # This file
├── setup.sh          # Automated environment bootstrapping
├── run.py            # Interactive terminal tester
└── knowledge/        # Recommended directory for your documents
    ├── data.txt
    └── prompt.txt
```

---

## 📄 License

MIT
