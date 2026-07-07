# KAG2

> _Last updated: 2026-02-23 — demo push test_

**Knowledge-Augmented Generation v2** — In-memory ingestion with Neo4j graph persistence and PostgreSQL pgvector for vector storage.
##
## Architecture

```
Text Input
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  INGESTION PIPELINE (in-memory)                              │
│                                                              │
│  1. Chunking (token-based, configurable overlap)             │
│  2. Entity & Relationship Extraction (LLM via ADT Gateway)  │
│  3. Build raw Knowledge Graph (NetworkX, in-memory)          │
│  4. Denoise:                                                 │
│     ├── Entity-Type Blocking (cluster similar entities)      │
│     ├── Ego + Neighbour Matching (refine merge candidates)   │
│     └── Direct Merge (merge confirmed duplicates)            │
│  5. Push denoised graph → Neo4j Aura                         │
│  6. Embed entities/relationships/chunks → pgvector (PG)      │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│  RETRIEVAL PIPELINE                                          │
│                                                              │
│  1. Keyword Extraction (LLM)                                 │
│  2. Entity & Relationship similarity → pgvector              │
│  3. Path Traversal → Neo4j Cypher queries                    │
│  4. Context Assembly (nodes + edges + paths + chunks)        │
│  5. LLM Answer Generation                                   │
└──────────────────────────────────────────────────────────────┘
```

## Storage Backends

| Component | Backend | Purpose | Required? |
|-----------|---------|---------|----------|
| In-memory Graph | NetworkX | Ingestion & denoising | Built-in |
| Persistent Graph | **Neo4j Aura** | Cypher-based retrieval, path traversal | Yes |
| Vector DB | **PostgreSQL + pgvector** | Entity/relationship/chunk similarity search | Yes |
| KV Store | **Redis** or JSON files | Document & chunk metadata, LLM response cache | Auto (Redis preferred, JSON file fallback) |

> **First-run setup:** A `.env` file is auto-created from `sample.env` on first run.
> Edit it with your credentials before starting the server. Redis is optional —
> if unavailable, KV data is stored in persistent JSON files on disk.

## Quick Start

### 1. Prerequisites

- Python 3.10+
- **Neo4j Aura** instance (or local Neo4j) — for persistent graph storage
- **PostgreSQL** with `pgvector` extension — for vector similarity search
- **Optional:** Redis — for faster KV cache (auto-falls back to JSON file storage)
- At least one LLM API key (Google, OpenAI, or Anthropic) in `.env`

### 2. Install Dependencies

```bash
cd KAG2
pip install -r requirements.txt
```

### 3. Configure Environment

A `.env` file is **auto-created** from `sample.env` on the first run.
Edit it with your credentials (LLM API keys, Neo4j, PostgreSQL, Redis):

```bash
# .env is auto-created; just edit it:
notepad .env   # Windows
# or: nano .env  # Linux/Mac
```

### 4. Set Up PostgreSQL pgvector

```sql
-- Enable the pgvector extension (run once)
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the database
CREATE DATABASE kag2;
```

Tables are auto-created on first run.

### 5. Set Up Redis (Optional)

Redis is recommended for better KV performance but not required.
If Redis is not running, KAG2 automatically uses persistent JSON files instead.

To use Redis, ensure it is running on `localhost:6379` (default) or configure
`REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD` in `.env`.

### 6. Run the Server

```bash
python app.py
# or: uvicorn app:app --host 0.0.0.0 --port 8003 --reload
```

Open [http://localhost:8003](http://localhost:8003) in your browser.

## Ingestion Metrics

Every ingestion writes a clean, per-document and total breakdown — nodes/edges,
LLM & embedding call counts, input/output tokens, and **model-aware** dollar
cost (extraction is billed at the `ENTITY_EXTRACTION_MODEL` rate, everything
else at `MODEL_NAME`) — to the file named by `INGESTION_METRICS_FILE` and to the
application logs (INFO summary + DEBUG detail). Point `INGESTION_METRICS_FILE`
at a mounted PVC path in production to keep the report across pod restarts.

See **[SETUP.md](SETUP.md)** for the full guide, including how the
baseline-vs-incremental mode is chosen for an empty-database multi-document
batch.

## Project Structure

```
KAG2/
├── app.py                    # FastAPI entry point
├── requirements.txt          # Python dependencies
├── sample.env                # Example environment configuration
├── .env                      # Actual environment configuration (gitignored)
├── README.md                 # This file  
├── templates/
│   └── index.html            # Web UI
└── core/
    ├── __init__.py            # Package initialisation
    ├── base.py                # Abstract storage interfaces & data classes
    ├── utils.py               # Embedding, hashing, logging, caching utilities
    ├── prompts.py             # LLM prompt templates
    ├── llm_bridge.py          # ADT Gateway LLM/embedding bridge
    ├── storage.py             # RedisKVStorage + NetworkXStorage
    ├── neo4j_storage.py       # Neo4jGraphStorage (Cypher-based)
    ├── pg_vector_storage.py   # PgVectorStorage (asyncpg + pgvector)
    ├── ingest.py              # Ingestion pipeline (chunking → entity extraction → denoising)
    ├── retrieve.py            # Retrieval pipeline (Cypher path traversal + pgvector similarity)
    └── rag.py                 # Main KAG2 orchestrator
```

## Key Differences from UnifiedKAG

| Feature | UnifiedKAG | KAG2 |
|---------|-----------|------|
| Graph Storage | File-based (GraphML) | **Neo4j Aura** (persistent, Cypher queries) |
| Vector DB | NanoVectorDB (in-memory) | **PostgreSQL pgvector** (persistent, HNSW index) |
| Ingestion | In-memory (NetworkX) | In-memory (NetworkX) → push to Neo4j |
| Retrieval | In-memory DFS | **Cypher-based path traversal** |
| Persistence | File-based only | Full DB persistence (survives restarts) |

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | Health check |
| `POST` | `/upload/text` | Ingest raw text |
| `POST` | `/upload/file` | Ingest PDF/DOCX/TXT file |
| `POST` | `/query` | Query the knowledge graph |
| `GET` | `/stats` | Graph statistics |

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `NEO4J_URI` | — | Neo4j connection URI |
| `NEO4J_USERNAME` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | — | Neo4j password |
| `NEO4J_DATABASE` | `neo4j` | Neo4j database name |
| `PG_HOST` | `localhost` | PostgreSQL host |
| `PG_PORT` | `5432` | PostgreSQL port |
| `PG_USER` | `postgres` | PostgreSQL user |
| `PG_PASSWORD` | `postgres` | PostgreSQL password |
| `PG_DATABASE` | `kag2` | PostgreSQL database |
| `PG_URI` | — | Full PostgreSQL URI (overrides individual PG_* vars) |
| `RAG_WORKING_DIR` | `./kag2_cache` | Working directory for cache files |
| `PORT` | `8003` | Server port |
| `RAG_CLEANUP_ON_EXIT` | `false` | Clean up cache on shutdown |
