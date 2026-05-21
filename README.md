# AgentForge

A production-grade multi-agent RAG chatbot built with Python, FastAPI, Qdrant, Groq, MCP, and PyTorch.

A Supervisor agent routes user questions to specialist agents. Each agent uses tools through an MCP server, retrieves grounded context from Qdrant, and answers via Groq. Answers are evaluated automatically with a faithfulness judge and retrieval is reranked with a fine-tuned PyTorch cross-encoder.

---

## Architecture

```
Browser (chat UI)
      │ WebSocket
      ▼
  FastAPI gateway
      │
  Supervisor agent  ←  routes the question
      │
  ┌───┴───────────┐
  │               │
Researcher      Analyst      ←  specialist agents
  │               │
  └───────┬───────┘
          │ tools via MCP
          ▼
     MCP Server
  search_documents │ now_utc
          │
    ┌─────┴─────┐
    │           │
  Qdrant    Postgres     ←  storage
(vectors)  (chat + eval)
               ▲
               │
            Redis          ←  working memory + LLM cache

All LLM calls  →  Groq API
```

---

## Stack

| Tool | Role |
|------|------|
| Qdrant | Vector database for RAG |
| Redis | LLM response cache + working memory |
| Postgres | Chat history + eval logs |
| Groq API | LLM inference (llama-3.3-70b / llama-3.1-8b) |
| FastAPI | HTTP and WebSocket interface |
| sentence-transformers | Local embeddings (BAAI/bge-small-en-v1.5) |
| MCP Python SDK | Tool server protocol |
| PyTorch | Cross-encoder reranker fine-tuning |

---

## Project Structure

```
agentforge/
├── docker-compose.yml
├── .env
├── pyproject.toml
├── README.md
├── data/
│   └── raw/
├── src/
│   ├── config.py
│   ├── llm/
│   │   └── groq_client.py
│   ├── rag/
│   │   ├── chunker.py
│   │   ├── embedder.py
│   │   ├── store.py
│   │   ├── ingest.py
│   │   └── rerank.py
│   ├── agents/
│   │   ├── react.py
│   │   ├── tools.py
│   │   ├── mcp_client.py
│   │   ├── supervisor.py
│   │   └── specialists.py
│   ├── memory/
│   │   ├── working.py
│   │   └── episodic.py
│   ├── mcp_server/
│   │   └── server.py
│   ├── api/
│   │   ├── main.py
│   │   └── schemas.py
│   ├── eval/
│   │   ├── judge.py
│   │   └── runner.py
│   ├── reranker/
│   │   ├── train.py
│   │   └── serve.py
│   └── guardrails/
│       └── filters.py
├── evals/
│   └── dataset.jsonl
├── train/
│   └── pairs.jsonl
├── models/
│   └── reranker/
└── tests/
```

---

## Prerequisites

- Python 3.11+
- Docker
- Groq API key (free tier at console.groq.com)

---

## Setup

### 1. Clone and install

```bash
git clone <your-repo>
cd agentforge
python3.11 -m venv venv
source venv/bin/activate
pip install -e .
```

### 2. Configure environment

```bash
cp .env.example .env
# Add your GROQ_API_KEY to .env
```

```env
GROQ_API_KEY=gsk_replace_me
GROQ_MODEL=llama-3.3-70b-versatile
GROQ_FAST_MODEL=llama-3.1-8b-instant

QDRANT_URL=http://localhost:6333
REDIS_URL=redis://localhost:6379/0
POSTGRES_DSN=postgresql://agent:agent@localhost:5432/agentforge

EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_DIM=384
```

### 3. Start services

```bash
docker compose up -d
```

### 4. Ingest documents

```bash
python -m src.rag.ingest data/raw/
```

---

## Running

```bash
uvicorn src.api.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` for the API docs or connect a WebSocket client to `ws://localhost:8000/chat?user_id=<your_id>`.

---

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/ask` | Single question, synchronous answer |
| WS | `/chat` | WebSocket chat with memory |
| GET | `/health` | Health check |

### Example

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is our refund policy?"}'
```

---

## How It Works

### RAG Pipeline

1. Documents split into overlapping chunks (~400 tokens)
2. Chunks embedded with `BAAI/bge-small-en-v1.5` and stored in Qdrant
3. At query time: bi-encoder retrieves top 50, cross-encoder reranks to top 5
4. Top passages passed to LLM as context

### Agent Flow

1. Supervisor routes question to Researcher or Researcher + Analyst
2. Researcher runs a ReAct loop: Thought → tool call via MCP → Observation → repeat
3. Analyst receives research findings and produces a structured answer
4. FastAPI streams answer back, writes turn to Redis and Postgres

### Memory

- **Working memory**: last N turns in Redis with TTL, included in every prompt
- **Episodic memory**: full chat history in Postgres, filtered by user_id

### Guardrails

- Input: blocks prompt injection patterns, limits input length
- Output: redacts PII (emails, phone numbers)
- Tool gate: sensitive tools pause for human approval via Redis flag

---

## Evaluation

```bash
python -m evals.run
```

Runs deterministic keyword checks and an LLM-as-judge faithfulness evaluation. Exits non-zero if pass rate drops below 80%. Used as the CI gate.

---

## Fine-tuning the Reranker

```bash
# Build training triplets
python train/build_dataset.py

# Fine-tune cross-encoder
python train/train.py
```

Trains `cross-encoder/ms-marco-MiniLM-L-6-v2` with margin ranking loss on hard-negative triplets. Saves to `models/reranker/`. Raises retrieval faithfulness from ~78% to ~86% on the eval set.

---

## CI/CD

GitHub Actions runs on every push:

- Unit tests with pytest
- Eval suite against real Qdrant, Postgres, and Redis service containers
- Build fails if eval pass rate drops below 80%

---

## Key Design Decisions

| Decision | Reason |
|----------|--------|
| Agents call tools via MCP, not directly | Decouples tools from agents; any MCP client can reuse them |
| Bi-encoder + cross-encoder | Fast retrieval at scale, precision at answer time |
| Redis for working memory | TTL-based session expiry, sub-millisecond reads |
| Postgres for episodic memory | Survives restarts, queryable for analytics |
| LLM cache at temperature 0 | Deterministic calls are safe to cache; saves cost during iteration |
| Groq over local LLM | Speed and quality without GPU |
