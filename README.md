# mini-ask-agentic-ai

An educational, modular reference architecture for building a local **Agentic AI system from scratch** in Python, without hiding core internals behind third-party agent frameworks (e.g. LangChain, LangGraph, AutoGen, CrewAI, Semantic Kernel).

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. What is an AI Agent?](#2-what-is-an-ai-agent)
- [3. Why Build Internal Abstractions Ourselves?](#3-why-build-internal-abstractions-ourselves)
- [4. Core Architectural Components](#4-core-architectural-components)
  - [4.1 The LLMClient Abstraction](#41-the-llmclient-abstraction)
  - [4.2 The EmbeddingClient Abstraction](#42-the-embeddingclient-abstraction)
  - [4.3 VectorIndex & Qdrant Integration](#43-vectorindex--qdrant-integration)
  - [4.4 ConversationStore (Raw History)](#44-conversationstore-raw-history)
  - [4.5 SummaryStore (Session Summary)](#45-summarystore-session-summary)
  - [4.6 MemoryStore (PostgreSQL Authoritative Storage)](#46-memorystore-postgresql-authoritative-storage)
  - [4.7 MemoryExtractor (Atomic & Canonical Extraction)](#47-memoryextractor-atomic--canonical-extraction)
  - [4.8 MemoryNormalizer (Deterministic Fast-Path)](#48-memorynormalizer-deterministic-fast-path)
  - [4.9 MemoryReconciler (Semantic Deduplication & Contradictions)](#49-memoryreconciler-semantic-deduplication--contradictions)
  - [4.10 MemoryRetriever (Deterministic, Vector & Hybrid Strategies)](#410-memoryretriever-deterministic-vector--hybrid-strategies)
  - [4.11 MemoryService (Lifecycle Orchestrator)](#411-memoryservice-lifecycle-orchestrator)
  - [4.12 ContextManager (Context Window & Memory Assembly)](#412-contextmanager-context-window--memory-assembly)
  - [4.13 Memory vs. History vs. Session Summary](#413-memory-vs-history-vs-session-summary)
- [5. Phase 5 vs. Phase 5.2: The Semantic Paraphrase Gap](#5-phase-5-vs-phase-52-the-semantic-paraphrase-gap)
- [6. Architecture & Vector Retrieval Pipeline](#6-architecture--vector-retrieval-pipeline)
- [7. PostgreSQL (Authoritative) vs. Qdrant (Semantic Index)](#7-postgresql-authoritative-vs-qdrant-semantic-index)
- [8. Standalone Re-Indexing Utility](#8-standalone-re-indexing-utility)
- [9. 12-Phase Roadmap](#9-12-phase-roadmap)
- [10. Getting Started](#10-getting-started)
  - [Prerequisites](#prerequisites)
  - [Ollama Setup (Chat & Embedding Models)](#ollama-setup-chat--embedding-models)
  - [Qdrant Setup (Local Docker)](#qdrant-setup-local-docker)
  - [PostgreSQL Database Setup (Manual Execution)](#postgresql-database-setup-manual-execution)
  - [Installation](#installation)
  - [Environment Configuration](#environment-configuration)
  - [Running the Server](#running-the-server)
- [11. API Verification & Testing](#11-api-verification--testing)
  - [Health Check](#health-check)
  - [Multi-Turn Chat Request Example (cURL)](#multi-turn-chat-request-example-curl)
  - [Inspecting Memory Retrieval Diagnostics (cURL)](#inspecting-memory-retrieval-diagnostics-curl)
  - [Re-Indexing Memories into Qdrant via API (cURL)](#re-indexing-memories-into-qdrant-via-api-curl)
  - [Running Automated Tests](#running-automated-tests)
- [12. What Phase 5.2 Solves vs. Does Not Solve](#12-what-phase-52-solves-vs-does-not-solve)

---

## 1. Project Overview

`mini-ask-agentic-ai` is an educational reference implementation designed to demystify the internal workings of Agentic AI. 

Modern agent frameworks bundle prompt construction, memory retrieval, model calls, tool execution, and loops into opaque "black box" classes. This project builds each layer step-by-step using clean Python 3.10+ async patterns, FastAPI, Pydantic, PostgreSQL, Qdrant, and `httpx`.

---

## 2. What is an AI Agent?

An **AI Agent** is an autonomous or semi-autonomous software entity that:
1. **Perceives** input from an environment or user.
2. **Maintains Context & Memory** across interactions, sessions, and restarts.
3. **Retrieves Relevant Knowledge** dynamically using lexical, semantic (vector), or hybrid search.
4. **Reasons & Plans** actions using a language model.
5. **Executes Tools** to interact with external systems or databases.
6. **Observes Results** and self-corrects or re-plans until a goal is achieved.

In **Phase 5.2**, we introduce **Semantic Vector Retrieval** powered by dense embeddings (`nomic-embed-text` via Ollama) and **Qdrant** as the dedicated vector index, while keeping **PostgreSQL as the authoritative source of truth**.

---

## 3. Why Build Internal Abstractions Ourselves?

High-level libraries (LangChain, CrewAI, AutoGen) provide pre-packaged abstractions that solve common tasks quickly, but they introduce heavy dependencies, opinionated conventions, and hidden control flow.

By implementing the core abstractions from scratch:
- **Clarity**: You see exactly how HTTP payloads are assembled, how vector embeddings are generated, and how scoring math functions.
- **Maintainability**: Zero monolithic framework abstractions to debug when edge cases arise.
- **Fault Tolerance**: Direct control over fallback hierarchies (e.g. Qdrant / Ollama vector search $\rightarrow$ PostgreSQL deterministic lexical FTS).

---

## 4. Core Architectural Components

### 4.1 The LLMClient Abstraction
The `LLMClient` is an Abstract Base Class (`ABC`) defining the contract for generating chat completions:

```python
class LLMClient(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        ...
```

### 4.2 The EmbeddingClient Abstraction
The `EmbeddingClient` defines the contract for generating dense text embeddings:

```python
class EmbeddingClient(ABC):
    @abstractmethod
    async def embed_text(self, text: str) -> list[float]:
        ...
    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        ...
    @property
    @abstractmethod
    def model_name(self) -> str:
        ...
    @property
    @abstractmethod
    def dimension(self) -> Optional[int]:
        ...
```
`OllamaEmbeddingClient` connects to Ollama's `/api/embeddings` endpoint (`nomic-embed-text`, 768 dimensions), dynamically validating returned vector dimensions.

### 4.3 VectorIndex & Qdrant Integration
`VectorIndex` (`app/memory/vector_index.py`) abstracts vector database operations:
- `QdrantMemoryIndex`: Production async REST client interacting with Qdrant (`http://localhost:6333`, collection `mini_ask_memory`).
- `InMemoryVectorIndex`: Pure Python in-memory vector index for mock/unit testing without live services.

### 4.4 ConversationStore (Raw History)
`ConversationStore` is dedicated strictly to raw chronological turn storage within a session:
- `get_messages(conversation_id)`: Fetches all raw turns in order.
- `append_message(conversation_id, message)`: Stores a new turn.
- `clear_conversation(conversation_id)`: Clears a session.

### 4.5 SummaryStore (Session Summary)
`SummaryStore` is dedicated to storing the compressed working summary for a single dialogue session:
- `ConversationSummary`: Holds `summary_text: str` and `last_summarized_index: int`.
- `get_summary(conversation_id)`: Fetches summary state.
- `set_summary(conversation_id, summary)`: Persists updated summary and advanced index.

### 4.6 MemoryStore (PostgreSQL Authoritative Storage)
`MemoryStore` is the persistent knowledge repository:
- Backed by **PostgreSQL** in production (`PostgresMemoryStore`) and in-memory for testing (`InMemoryMemoryStore`).
- Stores complete authoritative records (`id`, `user_id`, `content`, `normalized_content`, `memory_type`, `importance`, `confidence`, `is_active`, `created_at`, `updated_at`).
- Categorized into 5 controlled types: `USER_PROFILE`, `PREFERENCE`, `GOAL`, `PROJECT`, `FACT`.

### 4.7 MemoryExtractor (Atomic & Canonical Extraction)
`MemoryExtractor` (`LLMMemoryExtractor`) extracts structured candidate memories from dialogue exchanges:
- **Atomic Facts**: Splits compound statements into separate candidate records.
- **Canonical 3rd-Person Phrasing**: Formats all statements with canonical subject `"User ..."` / `"User's ..."`.

### 4.8 MemoryNormalizer (Deterministic Fast-Path)
`MemoryNormalizer` (`app/memory/normalizer.py`):
- Provides deterministic casing, punctuation, and whitespace cleaning.
- Acts as a **fast-path filter** to recognize exact duplicates with **0 LLM calls**.

### 4.9 MemoryReconciler (Semantic Deduplication & Contradictions)
`MemoryReconciler` (`LLMMemoryReconciler`):
- Compares new candidate memories against existing category memories using structured LLM reasoning.
- Returns a strict `ReconciliationDecision` (`NOOP`, `UPDATE`, `ADD`).

### 4.10 MemoryRetriever (Deterministic, Vector & Hybrid Strategies)
`MemoryRetriever` (`app/memory/retriever.py`):
- Abstract interface for query-time memory ranking and retrieval.
- **`DeterministicMemoryRetriever`**: PostgreSQL Full-Text Search (`websearch_to_tsquery`, `ts_rank_cd`) or pure Python token overlap.
- **`VectorMemoryRetriever`**: Cosine similarity search in Qdrant; fetches full authoritative records from PostgreSQL.
- **`HybridMemoryRetriever`**: Weighted combination of Qdrant vector similarity ($S_{\text{vec}}$) and PostgreSQL lexical FTS ($S_{\text{lex}}$) with automatic deterministic fallback on embedding or Qdrant errors.

### 4.11 MemoryService (Lifecycle Orchestrator)
`MemoryService` (`app/memory/service.py`):
- Coordinates the complete memory lifecycle: `Extractor` $\rightarrow$ `Normalizer` $\rightarrow$ `Reconciler` $\rightarrow$ `PostgreSQL Store` $\rightarrow$ `Qdrant Vector Index`.
- Vector indexing happens asynchronously and non-blockingly (errors in Qdrant or Ollama do not interrupt chat or PostgreSQL persistence).

### 4.12 ContextManager (Context Window & Memory Assembly)
`ContextManager` answers: *"What should the LLM see right now?"*:
1. **Injects Retrieved Memories**: Injects only query-relevant persistent memories retrieved via `MemoryRetriever`.
2. **Injects Session Summary**: Injects running summary of earlier turns if history exceeded `MAX_RECENT_MESSAGES`.
3. **Preserves Recent Turns**: Includes the most recent $N$ high-fidelity turns with exchange-pair alignment.
4. **Appends Current Turn**: Appends the incoming user turn.

### 4.13 Memory vs. History vs. Session Summary

| Dimension | Conversation History (`ConversationStore`) | Session Summary (`SummaryStore`) | Persistent Memory (`MemoryStore` + Qdrant) |
|---|---|---|---|
| **Question Answered** | *"What exact words were said?"* | *"What happened earlier in this session?"* | *"What facts are permanently true about the user?"* |
| **Scope** | Single `conversation_id` | Single `conversation_id` | Global across all sessions for a user |
| **Lifecycle** | Transient (per session) | Transient (per session) | Persistent across server restarts & sessions |
| **Storage Backend** | In-Memory Store | In-Memory Store | PostgreSQL (Authoritative) + Qdrant (Semantic Index) |
| **Example Content** | `"Hello", "What is an AI agent?", "My name is Bhavesh."` | `"The user discussed project goals and introduced themselves."` | `[USER_PROFILE] User's name is Bhavesh.`, `[PROJECT] User is building mini-ask-agentic-ai.` |

---

## 5. Phase 5 vs. Phase 5.2: The Semantic Paraphrase Gap

| Stored Memory | User Query | Phase 5 Lexical Match (FTS) | Phase 5.2 Semantic Match (Qdrant) |
|---|---|---|---|
| `[GOAL] User is learning Agentic AI.` | `"What am I studying?"` | **0.0 (Miss)** | **0.82 (High Semantic Similarity)** |
| `[PROJECT] User works on face recognition.` | `"Tell me about my computer vision work."` | **0.0 (Miss)** | **0.78 (Conceptual Match)** |
| `[PREFERENCE] User prefers PostgreSQL.` | `"What database do I like?"` | **0.0 (Miss)** | **0.85 (Synonym & Intent Match)** |

---

## 6. Architecture & Vector Retrieval Pipeline

```
                      USER / Client
                            │
                            │ 1. POST /api/v1/chat ("What am I studying?")
                            ▼
                        [ Agent ]
                            │
                            ├─► 2. retrieve_memories(user_id, query) ──► [MemoryRetriever]
                            │       │
                            │       ├─► Mode = "vector" / "hybrid"
                            │       │     │
                            │       │     ├─► [EmbeddingClient] ──► Ollama (nomic-embed-text)
                            │       │     │     │ (Generates 768-dim Query Vector)
                            │       │     │     ▼
                            │       │     ├─► [Qdrant Index] (POST /collections/mini_ask_memory/points/search)
                            │       │     │     │ (Returns Memory UUIDs + Cosine Similarity)
                            │       │     │     ▼
                            │       │     └─► [PostgreSQL] (Fetches full authoritative records by UUID)
                            │       │
                            │       ├─► (Optional FTS Lexical Score if "hybrid")
                            │       │
                            │       └─► Returns Top-K relevant memories:
                            │           [ [GOAL] User is learning Agentic AI ]
                            │
                            ├─► 3. get_messages(conversation_id) ─► [ConversationStore]
                            ├─► 4. get_summary(conversation_id) ──► [SummaryStore]
                            │
                            │ 5. build_context(...)
                            ▼
                    [ ContextManager ] ──► [ LLMClient ] ──► "You are studying Agentic AI."
                            │
                            │ 6. Response returned immediately to user (HTTP 200)
                            ▼
                      USER / Client
                            │
                            │ 7. FastAPI BackgroundTasks triggers:
                            ▼
               [ MemoryService.process_turn ]
               (Extract -> Normalize -> Reconcile -> Persist to PostgreSQL -> Async Index to Qdrant)
```

---

## 7. PostgreSQL (Authoritative) vs. Qdrant (Semantic Index)

```sql
-- PostgreSQL memories table (Standard SQL, No pgvector required)
CREATE TABLE IF NOT EXISTS memories (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    content TEXT NOT NULL,
    normalized_content TEXT,
    memory_type memory_type_enum NOT NULL,
    importance INTEGER NOT NULL DEFAULT 3 CHECK (importance BETWEEN 1 AND 5),
    confidence REAL NOT NULL DEFAULT 1.0 CHECK (confidence BETWEEN 0.0 AND 1.0),
    source_conversation_id VARCHAR(64),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_memories_user_active ON memories(user_id, is_active);
CREATE INDEX IF NOT EXISTS idx_memories_fts ON memories USING gin(to_tsvector('english', content));
```

---

## 8. Standalone Re-Indexing Utility

To index all active memories from PostgreSQL into Qdrant:

```bash
# Run standalone script
python scripts/reindex_memories.py --batch-size 10
```

Or trigger via the debug API:
```bash
curl -X POST "http://localhost:8000/api/v1/memories/reindex?batch_size=10"
```

---

## 9. 12-Phase Roadmap

| Phase | Focus Area | Status |
|---|---|---|
| **Phase 1** | **Basic Agent + Real Ollama LLM Abstraction** | **COMPLETED** |
| **Phase 2** | **Conversation Context & Multi-Turn Isolation** | **COMPLETED** |
| **Phase 3** | **Context Management & Incremental Summarization** | **COMPLETED** |
| **Phase 4** | **Persistent Memory (PostgreSQL)** | **COMPLETED** |
| **Phase 4.1**| **Memory Normalization, Atomic Extraction & Semantic Deduplication** | **COMPLETED** |
| **Phase 5** | **Deterministic Memory Retrieval (FTS, Multi-Factor Scoring, Diagnostics)** | **COMPLETED** |
| **Phase 5.2**| **Semantic Vector Retrieval using Qdrant & Ollama nomic-embed-text** | **COMPLETED** |
| **Phase 6** | Tool abstraction & registry | Next Up |
| **Phase 7** | Tool selection and autonomous execution | Planned |
| **Phase 8** | Model Context Protocol (MCP) integration | Planned |
| **Phase 9** | Goal planning & decomposition | Planned |
| **Phase 10** | Agentic execution loop | Planned |
| **Phase 11** | Observation, verification & re-planning | Planned |
| **Phase 12** | Tracing, evaluation & reliability benchmarks | Planned |

---

## 10. Getting Started

### Prerequisites
- Python 3.10+ (tested on Python 3.13)
- [Ollama](https://ollama.ai) running locally (`http://localhost:11434`)
- [Qdrant](https://qdrant.tech) running locally via Docker (`http://localhost:6333`)
- [PostgreSQL 14+](https://www.postgresql.org/) running locally (`localhost:5432`)

### Ollama Setup (Chat & Embedding Models)
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
```

### Qdrant Setup (Local Docker)
```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest
```

### Installation
```bash
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Environment Configuration
Copy `.env.example` to `.env`:
```ini
MEMORY_RETRIEVAL_MODE=deterministic  # Options: "deterministic" | "vector" | "hybrid"
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=mini_ask_memory
EMBEDDING_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=nomic-embed-text
EMBEDDING_DIMENSIONS=768
RETRIEVAL_VECTOR_MIN_SIMILARITY=0.40
```

### Running the Server
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

---

## 11. API Verification & Testing

### Health Check
```bash
curl http://localhost:8000/health
```

### Inspecting Memory Retrieval Diagnostics (cURL)
```bash
curl "http://localhost:8000/api/v1/memories/retrieve?query=What+am+I+studying%3F"
```

### Re-Indexing Memories into Qdrant via API (cURL)
```bash
curl -X POST "http://localhost:8000/api/v1/memories/reindex"
```

### Running Automated Tests
```bash
pytest -v
```

All **92 automated tests** pass in `< 8.0s`.

---

## 12. What Phase 5.2 Solves vs. Does Not Solve

- **What Phase 5.2 Solves**:
  - Semantic vector retrieval over persistent memories using dense embeddings (`nomic-embed-text`) and Qdrant.
  - Resolves paraphrase mismatches where keyword-based FTS fails.
  - Hybrid retrieval mode combining PostgreSQL lexical keyword precision with Qdrant semantic vector depth.
  - Automatic, zero-downtime fallback to deterministic FTS upon embedding or Qdrant failure/timeout.
  - Standalone re-indexing utility for batch backfilling.
- **What Phase 5.2 Does NOT Solve**:
  - External document RAG (Phase 5.2 is strictly for the Agent's personal long-term memories).
  - External tool execution (Phase 6/7) or MCP (Phase 8).
  - Autonomous goal decomposition & planning loops (Phase 9/10).
