# KAG Setup — In-Process Ingestion

This guide covers running KAG: a FastAPI app with an **in-process** ingestion
pipeline (chunking → OpenIE extraction → denoising/merging → push to Neo4j +
pgvector + Redis). The data services (Redis, Neo4j, Postgres) run in Docker; the
app itself runs on the host.

---

## 1. Pipeline

Ingestion runs entirely inside the API process:

```
   documents ──► chunk + OpenIE extraction (per passage, concurrent)
                          │
                          ▼
              global denoise + build (baseline)  OR  reconcile + delta (incremental)
                          │
                          ▼
                 Neo4j · pgvector · Redis
```

Extraction uses the cheaper `ENTITY_EXTRACTION_MODEL` (default
`gemini-2.5-flash-lite`) with up to `ENTITY_EXTRACTION_MAX_GLEANING` gleaning
rounds (default `3`); relation-summarisation and QA use `MODEL_NAME`.

---

## 2. Baseline vs Incremental — how the mode is chosen

The decision is made **once per ingestion call**, based on whether the
persistent graph is already populated.

| Database state at ingest time | Mode | What runs |
|---|---|---|
| **Empty** graph | **baseline** | All documents are pooled and the global denoise (entity-type blocking → ego+neighbour matching → direct merge → edge-merge) runs across the **entire batch at once**, then builds + pushes the KG. |
| **Populated** graph | **incremental** | The new docs are reconciled against the existing graph (anchor detection, cross-batch local denoise, global reconcile, relation resolution) and delta-persisted. |

### Empty database + a multi-document batch (the common first ingest)

1. You POST N documents in **one** call (`/upload/texts` or `/upload/files`).
2. The graph is empty → **mode = baseline**.
3. All N documents are pooled and the global denoise runs over the **whole
   corpus** — so an entity mentioned in several documents is de-duplicated into
   **one connected node**.

A **second** ingest call (graph now populated) → **incremental**, reconciling
the new batch against what baseline produced.

---

## 3. Prerequisites

- Docker + Docker Compose v2 (`docker compose`)
- Python 3.10+ on the host
- An LLM API key (Google / OpenAI / Anthropic)

---

## 4. Configure

```bash
cp sample.env .env
# Edit .env: set your LLM key (e.g. GOOGLE_API_KEY) and review the defaults.
```

Key settings (see `sample.env` for the full list):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_NAME` | `gemini-2.5-flash` | Model for relation-summarisation + QA |
| `ENTITY_EXTRACTION_MODEL` | `gemini-2.5-flash-lite` | Model for entity/triplet extraction (billed at its own rate) |
| `ENTITY_EXTRACTION_MAX_GLEANING` | `3` | Max gleaning rounds during triplet extraction |
| `INGESTION_METRICS_FILE` | `ingestion_metrics.log` | Where the per-document + total metrics report is written (point at a PVC path in prod) |
| `EMBEDDING_BATCH_SIZE` | `256` | Texts per embedding batch |
| `LLM_MAX_CONCURRENCY` / `EMBEDDING_MAX_CONCURRENCY` | `6` / `5` | Outbound call concurrency caps |

### 4a. Vertex AI (project-based) auth — reuse your gcloud login

If you use **Vertex AI** instead of an API key, the code authenticates with the
**Application Default Credentials** from the login you already did:

```bash
gcloud auth application-default login
```

Then set the project + location and go:

```ini
GOOGLE_API_KEY=                       # leave blank in Vertex mode
MODEL_PROVIDER=google_genai
MODEL_NAME=gemini-2.5-flash
ENTITY_EXTRACTION_MODEL=gemini-2.5-flash-lite
MODEL_PROJECT_ID=your-gcp-project
MODEL_LOCATION=us-central1
GOOGLE_GENAI_USE_VERTEXAI=true
GOOGLE_CLOUD_PROJECT=your-gcp-project
```

---

## 5. Start the data services

```bash
# Data services (Redis, Neo4j, Postgres) + create tables/extensions:
make setup-db
```

| Target | Action |
|---|---|
| `make up` | Start the data services |
| `make setup-db` | Start services + create pgvector tables / Neo4j constraints |
| `make logs` | Follow data-service logs |
| `make status` | `docker compose ps` |
| `make down` / `make clean` | Stop everything / also remove volumes |

---

## 6. Start the API (host)

```bash
pip install -r requirements.txt
python app.py            # serves on http://localhost:8034
```

---

## 7. Ingest a multi-document batch

```bash
curl -s -X POST localhost:8034/upload/files \
  -F 'files=@d1.pdf' -F 'files=@d2.pdf' -F 'files=@d3.pdf'
```

The HTTP response is a stats JSON including an `ingestion_metrics` block with
the per-document and total breakdown.

---

## 8. Ingestion metrics report

Every ingestion writes a clean report — **per document**: nodes extracted,
edges, LLM calls, embedding calls, LLM input/output tokens, embedding tokens,
and model-aware LLM + embedding cost; plus **totals** across all files — to:

- the file named by `INGESTION_METRICS_FILE` (appended, timestamped), and
- the application logs (an INFO summary and a DEBUG full dump).

Costs are computed with the model each job actually used (extraction at
`ENTITY_EXTRACTION_MODEL` rates, everything else at `MODEL_NAME`), so the dollar
figures reflect the real model mix. In Kubernetes, set
`INGESTION_METRICS_FILE=/var/data/kag/ingestion_metrics.log` and mount a PVC at
that path to inspect the report from the volume.

---

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| App can't read `.env` | `cp sample.env .env` first |
| App can't reach the DBs | Run `make setup-db`; confirm `NEO4J_PASSWORD` / `PG_*` match `docker-compose.kag.yml` |
| Cost shows `$0.00` | Install `tokencost` (in `requirements.txt`) or add the model to the built-in price table in `core/llm_bridge.py` |
| Tune LLM rate | `LLM_MAX_CONCURRENCY` / `EMBEDDING_MAX_CONCURRENCY` |
