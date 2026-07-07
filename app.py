"""
app.py  –  adt_KAG FastAPI Server (Persistent Storage)
======================================================
Single entry-point that exposes the adt_KAG GraphRAG pipeline as a REST API.
All data persisted to Neo4j (graph), pgvector (embeddings), Redis (KV).


Architecture (from the HELP paper, Fig. 1)
-------------------------------------------
    Browser / curl
        │
        v
    FastAPI  (app.py)                   <- you are here
        │
        v
    AdtKagPipeline  (core/help_pipeline.py)   <- orchestrator
        ├── Neo4j    – graph structure (entities + triplet edges)
        ├── pgvector – triplet & passage embeddings
        ├── Redis    – passages, Φ index, triplet metadata
        │
        ├── ingest()   → Phase I:  KG Construction → push to all stores
        └── query()    → load from stores → Phase II + III + LLM


Endpoints
---------
GET   /              → HTML UI
GET   /health        → health check
POST  /upload/texts  → ingest a single raw text document (JSON)
POST  /upload/files  → ingest one or more files (PDF, DOCX, PPTX, HTML, TXT, MD)
POST  /query         → run adt_KAG pipeline (full retrieval + QA)
GET   /stats         → pipeline statistics (Neo4j + pgvector + Redis)
POST  /clear         → clear ALL data
POST  /clear/neo4j   → clear Neo4j graph only
POST  /clear/postgres → clear pgvector tables only
POST  /clear/redis   → clear Redis hashes only
GET   /query/graph   → graph visualization data (Cytoscape.js JSON)


Running
-------
    cd adt_KAG
    uvicorn app:app --host 0.0.0.0 --port 8034 --reload


Or simply:
    python app.py          <- reads PORT from .env (default 8034)


Then open: http://localhost:8034
"""


import asyncio
import atexit
import json
import logging
import os
import shutil
import signal
import time
import traceback
from contextlib import asynccontextmanager
from typing import List, Optional


# -- Load .env before anything else -------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_ENV_PATH = os.path.join(_PROJECT_ROOT, ".env")
_SAMPLE_ENV_PATH = os.path.join(_PROJECT_ROOT, "sample.env")


if not os.path.isfile(_ENV_PATH) and os.path.isfile(_SAMPLE_ENV_PATH):
    shutil.copy2(_SAMPLE_ENV_PATH, _ENV_PATH)
    print("[Setup] Created .env from sample.env — edit it with your credentials")


if os.path.isfile(_ENV_PATH):
    try:
        from dotenv import load_dotenv
        load_dotenv(_ENV_PATH, override=True)
    except ImportError:
        pass


from fastapi import APIRouter, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field


from core.help_pipeline import AdtKagPipeline, AdtKagHyperConfig
from core.config import get_kag_settings
from core.redis_storage import flush_adt_kag_redis, close_redis


# -- Setup logging ------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ],
)
logger = logging.getLogger("adt_KAG")

# -- Templates ----------------------------------------------------------------
_TEMPLATES_DIR = os.path.join(_PROJECT_ROOT, "templates")
templates = Jinja2Templates(directory=_TEMPLATES_DIR) if os.path.isdir(_TEMPLATES_DIR) else None


# ═══════════════════════════════════════════════════════════════════════════════
#  Global pipeline instance
# ═══════════════════════════════════════════════════════════════════════════════


pipeline: Optional[AdtKagPipeline] = None


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialize the adt_KAG pipeline and connect to persistent stores."""
    global pipeline


    logger.info("Initializing adt_KAG pipeline")


    try:
        config = AdtKagHyperConfig.from_env()
        pipeline = AdtKagPipeline(config=config)


        # Try to load existing KG from persistent stores (Neo4j + pgvector + Redis)
        try:
            loaded = await pipeline.load_from_stores()
            if loaded:
                logger.info("Loaded existing Knowledge Graph from persistent stores")
            else:
                logger.info("No existing data in persistent stores — ready for ingestion")
        except Exception as e:
            logger.warning(f"Could not load from persistent stores: {e}")


        # Check Neo4j connectivity
        try:
            neo4j_stats = await pipeline.neo4j.graph_stats()
            logger.info(f"Neo4j connected — {neo4j_stats.get('nodes', 0)} nodes, {neo4j_stats.get('edges', 0)} edges")
        except Exception as e:
            logger.warning(f"Could not reach Neo4j: {e}")

        try:
            warmup_report = await pipeline.warmup_runtime()
            logger.info("Persistent store warm-up report: %s", warmup_report)
        except Exception as e:
            logger.warning(f"Persistent store warm-up failed: {e}")


        logger.info(
            f"adt_KAG ready: N={config.N}, n={config.n}, k={config.k}, "
            f"M={config.M}, L={config.L}"
        )
    except Exception as e:
        logger.error(f"adt_KAG init failed: {e}\n{traceback.format_exc()}")

    # Pre-warm ADT LLM gateway (construct_llm pattern)
    try:
        from core.llm_bridge import _ensure_gateway
        _ensure_gateway()
    except Exception as e:
        logger.warning(f"ADT gateway init skipped: {e}")

    # Pre-warm Google embedding model (cached singleton)
    try:
        from core.llm_bridge import warm_embedding_model
        await warm_embedding_model()
        logger.info("Google embedding model pre-warmed")
    except Exception as e:
        logger.warning(f"Embedding model pre-warm failed: {e}")

    # Pre-warm LLM connection with a test inference
    try:
        from core.llm_bridge import llm_complete
        t_llm = time.time()
        await llm_complete(
            prompt="Reply with 'Ready' in one word.",
            system_prompt="You are a test assistant.",
        )
        logger.info(f"LLM connection pre-warmed in {time.time() - t_llm:.1f}s")
    except Exception as e:
        logger.warning(f"LLM warmup failed: {e}")

    # Register atexit for Redis cleanup
    def _atexit_redis():
        try:
            close_redis()
        except Exception:
            pass
    atexit.register(_atexit_redis)


    yield


    # -- Shutdown --
    if pipeline is not None:
        try:
            logger.info("Shutting down adt_KAG — closing connections (data preserved)...")
            await pipeline.close()
        except Exception as e:
            logger.warning(f"Shutdown error: {e}")


    logger.info("adt_KAG shut down")


# ═══════════════════════════════════════════════════════════════════════════════
#  FastAPI App
# ═══════════════════════════════════════════════════════════════════════════════


app = FastAPI(
    title="adt_KAG - GraphRAG",
    description="HyperNode Expansion & Logical Path-Guided Evidence Localization (Neo4j + pgvector + Redis)",
    version="2.0.0",
    openapi_url="/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

router = APIRouter()

# -- CORS (allow adt-ui to connect) -------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -- Health Check --------------------------------------------------------------


@router.get("/health")
async def health():
    return {
        "status": "ok",
        "pipeline_ready": pipeline is not None and pipeline.is_ready,
    }


# -- HTML UI -------------------------------------------------------------------


def _render_index(request: Request) -> HTMLResponse:
    if templates is not None:
        return templates.TemplateResponse("index.html", {"request": request})
    return HTMLResponse(
        """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="utf-8">
            <title>adt_KAG</title>
        </head>
        <body>
            <h1>adt_KAG</h1>
            <p>The API is running.</p>
            <p>Use /health, /stats, /upload/text, /query, and /query/progressive for service access.</p>
        </body>
        </html>
        """.strip()
    )


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request):
    return _render_index(request)


# -- Ingest Text ---------------------------------------------------------------


# -- Scoring Mode Toggle (for A/B accuracy testing) ---------------------------

class ScoringModeRequest(BaseModel):
    mode: str = Field("compositional", description="'compositional' (fast NumPy) or 'embedding' (per-candidate API)")

@router.post("/scoring_mode")
async def set_scoring_mode(body: ScoringModeRequest):
    """Toggle HyperNode scoring between compositional (new) and embedding (old) algorithms."""
    import retrieval.hypernode as hn_module
    if body.mode not in ("compositional", "embedding"):
        return JSONResponse({"detail": "mode must be 'compositional' or 'embedding'"}, status_code=400)
    hn_module.SCORING_MODE = body.mode
    logger.info(f"Scoring mode changed to: {body.mode}")
    return JSONResponse({"scoring_mode": body.mode})

@router.get("/scoring_mode")
async def get_scoring_mode():
    import retrieval.hypernode as hn_module
    return JSONResponse({"scoring_mode": hn_module.SCORING_MODE})


def _extract_pdf_text_pymupdf(content: bytes, filename: str) -> str:
    """Fast PDF → text extraction via PyMuPDF (fitz).

    An order of magnitude faster than docling (no layout / table-structure ML
    models). The deterministic table parser (``ingestion.table_extraction``)
    recovers the 2-column ``Label: Value`` blocks from this flattened text, and
    narrative chunking is unaffected — so we trade docling's heavy table markdown
    for a large speedup with no loss on this corpus.
    """
    import io
    import fitz  # PyMuPDF

    parts: list[str] = []
    with fitz.open(stream=io.BytesIO(content), filetype="pdf") as doc:
        for page in doc:
            parts.append(page.get_text())
    return "\n".join(parts)


def _extract_markdown(content: bytes, filename: str) -> str:
    """Extract text/Markdown from a document.

    * ``.txt / .md / .csv`` → plain UTF-8 decode.
    * ``.pdf`` → fast PyMuPDF text extraction (see ``_extract_pdf_text_pymupdf``).
    * DOCX / PPTX / HTML → docling markdown (rare here; kept for fidelity).

    Parse time is logged so the ingestion cost breakdown is visible.
    """
    ext = os.path.splitext(filename)[1].lower()
    parse_started = time.perf_counter()

    # Plain-text formats: return as-is
    if ext in (".txt", ".md", ".csv"):
        text = content.decode("utf-8", errors="replace")
        logger.info("Parsed '%s' (%s) in %.2fs", filename, ext, time.perf_counter() - parse_started)
        return text

    # PDF: fast path via PyMuPDF
    if ext == ".pdf":
        text = _extract_pdf_text_pymupdf(content, filename)
        if not text or not text.strip():
            raise ValueError(f"PyMuPDF produced empty output for '{filename}'")
        logger.info(
            "Parsed PDF '%s' via PyMuPDF in %.2fs (%d chars)",
            filename, time.perf_counter() - parse_started, len(text),
        )
        return text

    # Structured formats (DOCX/PPTX/HTML): use docling for markdown extraction
    import io
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling_core.types.io import DocumentStream

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = False

    stream = DocumentStream(name=filename, stream=io.BytesIO(content))
    converter = DocumentConverter(
        format_options={
            "pdf": PdfFormatOption(pipeline_options=pipeline_options),
        }
    )
    result = converter.convert(stream)
    md_text = result.document.export_to_markdown()
    if not md_text or not md_text.strip():
        raise ValueError(f"Docling produced empty output for '{filename}'")
    logger.info(
        "Parsed '%s' via docling in %.2fs", filename, time.perf_counter() - parse_started,
    )
    return md_text


# -- Batch Ingest Texts --------------------------------------------------------


class IngestTextRequest(BaseModel):
    text: str = Field(..., description="Raw text to ingest")
    doc_id: Optional[str] = Field(None, description="Optional document identifier")
    similarity_threshold: float = Field(0.95, ge=0.80, le=1.0, description="Deduplication threshold (0.80–1.0)")
    chunk_max_tokens: int = Field(1200, ge=100, le=8000, description="Max tokens per chunk")
    chunk_overlap_tokens: int = Field(100, ge=0, le=1000, description="Overlap tokens between chunks")


@router.post("/upload/texts")
async def upload_texts(body: IngestTextRequest):
    """
    Ingest a single raw text document into the knowledge graph.

    Body
    ----
    ``text``: the raw text string to ingest.
    ``doc_id``: optional document identifier.
    """
    global pipeline
    if pipeline is None:
        return JSONResponse({"detail": "Pipeline not initialized"}, status_code=503)

    text = body.text.strip()
    if not text:
        return JSONResponse(
            {"detail": "No text provided. Send {\"text\": \"your text\", \"doc_id\": \"optional\"}"},
            status_code=400,
        )

    try:
        stats = await pipeline.ingest(
            text=text,
            doc_id=body.doc_id or None,
            similarity_threshold=max(0.80, min(1.0, body.similarity_threshold)),
            chunk_max_tokens=body.chunk_max_tokens,
            chunk_overlap_tokens=body.chunk_overlap_tokens,
        )
        return JSONResponse({"status": "ok", "n_docs": 1, "stats": stats})
    except Exception as e:
        logger.error(f"Text ingestion error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"detail": str(e)}, status_code=500)


# -- Batch Ingest Files --------------------------------------------------------


@router.post("/upload/files")
async def upload_files(
    files: List[UploadFile] = File(..., description="One or more files to ingest (PDF, DOCX, PPTX, HTML, TXT, MD)"),
    similarity_threshold: float = Form(0.95),
    chunk_max_tokens: int = Form(1200),
    chunk_overlap_tokens: int = Form(100),
):
    """
    Upload and ingest multiple files (TXT, PDF, DOCX, MD) as a single batch.

    All files are extracted in parallel and processed together so that
    entities shared across files produce connected graph nodes.

    Latency/accuracy behaviour
    --------------------------
    * First batch (empty graph): global denoising runs across all files.
    * Subsequent batches: extraction runs in parallel, then a single
      pooled anchor-detection pass links shared entities.
    """
    global pipeline
    if pipeline is None:
        return JSONResponse({"detail": "Pipeline not initialized"}, status_code=503)

    if not files:
        return JSONResponse({"detail": "No files provided"}, status_code=400)

    docs = []
    for file in files:
        try:
            content_bytes = await file.read()
            filename = file.filename or "unknown"
            # Extract structured markdown (preserves headings, tables, lists)
            text = _extract_markdown(content_bytes, filename)

            text = text.strip()
            if not text:
                logger.warning(f"Skipping empty file: {filename}")
                continue

            doc_id = os.path.splitext(filename)[0]
            docs.append({"content": text, "id": doc_id})
        except Exception as e:
            logger.error(f"Failed to extract text from '{file.filename}': {e}")
            return JSONResponse(
                {"detail": f"Failed to read file '{file.filename}': {e}"},
                status_code=400,
            )

    if not docs:
        return JSONResponse({"detail": "All files were empty or unsupported"}, status_code=400)

    threshold = max(0.80, min(1.0, similarity_threshold))

    # Single file — fall back to the single-doc path
    if len(docs) == 1:
        d = docs[0]
        try:
            stats = await pipeline.ingest(
                text=d["content"],
                doc_id=d["id"],
                similarity_threshold=threshold,
                chunk_max_tokens=chunk_max_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
            )
            return JSONResponse({
                "status": "ok",
                "n_docs": 1,
                "message": f"Ingested '{d['id']}' with {stats.get('num_triplets', 0)} triplets",
                "stats": stats,
            })
        except Exception as e:
            logger.error(f"File ingestion error: {e}\n{traceback.format_exc()}")
            return JSONResponse({"detail": str(e)}, status_code=500)

    try:
        stats = await pipeline.ingest_batch(
            documents=docs,
            similarity_threshold=threshold,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
        )
        return JSONResponse({
            "status": "ok",
            "n_docs": len(docs),
            "message": f"Batch ingested {len(docs)} files",
            "stats": stats,
        })
    except Exception as e:
        logger.error(f"Batch file ingestion error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"detail": str(e)}, status_code=500)


# -- Query ---------------------------------------------------------------------


class QueryRequest(BaseModel):
    query: str = Field(..., description="Question to answer using the knowledge graph")
    retrieval_mode: str = Field("hybrid", description="'hybrid' (default) or 'graph_only' (skip Phase III)")
    confidence_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Enable progressive multi-hop with early exit at this confidence level")
    max_hops: Optional[int] = Field(None, gt=0, le=20, description="Max expansion hops for progressive mode (default: 10)")
    threads: Optional[int] = Field(None, gt=0, description="Alias for max_hops (backward-compatible)")
    N: int = Field(2, ge=1, le=10, description="Number of expansion hops")
    n: int = Field(3, ge=1, le=20, description="Initial seed triple size")
    k: int = Field(50, ge=1, le=500, description="HyperNode beam search size")
    M: int = Field(4, ge=1, le=20, description="Logical path-guided passage quota")
    L: int = Field(5, ge=1, le=50, description="Number of naive chunks added by dense retrieval")


@router.post("/query")
async def query_endpoint(body: QueryRequest):
    """
    Run the full adt_KAG pipeline:
    Phase II (HyperNode Expansion) → Phase III (Evidence Localization) → LLM Answer
    """
    global pipeline
    if pipeline is None:
        return JSONResponse({"detail": "Pipeline not initialized"}, status_code=503)

    try:
        question = body.query.strip()
        if not question:
            return JSONResponse({"detail": "No query provided"}, status_code=400)

        # Optional query hyperparameters (override config defaults)
        query_overrides = {"N": body.N, "n": body.n, "k": body.k, "M": body.M, "L": body.L}

        # Retrieval mode
        retrieval_mode = body.retrieval_mode if body.retrieval_mode in ("hybrid", "graph_only") else "hybrid"

        # Progressive mode (with confidence threshold)
        use_progressive = (body.confidence_threshold is not None or
                           (body.threads is not None and body.threads > 0))

        if use_progressive:
            ct = float(body.confidence_threshold) if body.confidence_threshold is not None else 0.85
            ct = max(0.0, min(1.0, ct))

            # max_hops: explicit > threads (compat) > default 10
            if body.max_hops is not None:
                mh = body.max_hops
            elif body.threads is not None:
                mh = body.threads
            else:
                mh = 10

            answer, trace = await pipeline.query_progressive(
                question=question,
                confidence_threshold=ct,
                max_hops=max(1, mh),
                n=query_overrides.get("n"),
                k=query_overrides.get("k"),
                M=query_overrides.get("M"),
                L=query_overrides.get("L"),
                retrieval_mode=retrieval_mode,
            )
        else:
            answer, trace = await pipeline.query(
                question=question,
                retrieval_mode=retrieval_mode,
                **query_overrides,
            )

        return JSONResponse({
            "status": "ok",
            "query": question,
            "answer": answer,
            "trace": trace,
        })

    except Exception as e:
        logger.error(f"Query error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"detail": str(e)}, status_code=500)


# -- Progressive Query (Streaming) ---------------------------------------------


from starlette.responses import StreamingResponse


class ProgressiveQueryRequest(BaseModel):
    query: str = Field(..., description="Question to answer using progressive multi-hop expansion")
    confidence_threshold: float = Field(0.85, ge=0.0, le=1.0, description="Early-exit confidence cutoff")
    max_hops: int = Field(10, ge=1, le=20, description="Max expansion hops")
    retrieval_mode: str = Field("hybrid", description="'hybrid' (default) or 'graph_only' (skip Phase III)")
    n: int = Field(3, ge=1, le=20, description="Initial seed triple size")
    k: int = Field(50, ge=1, le=500, description="HyperNode beam search size")
    M: int = Field(4, ge=1, le=20, description="Logical path-guided passage quota")
    L: int = Field(5, ge=1, le=50, description="Number of naive chunks added by dense retrieval")


@router.post("/query/progressive")
async def query_progressive_endpoint(body: ProgressiveQueryRequest):
    """
    Progressive multi-hop query with streaming NDJSON events.

    Returns a stream of server-sent events showing hop-by-hop progress:
      - setup events (started/complete)
      - hop_start events (expanding/scoring)
      - hop_result events (confidence per hop)
      - winner/done event (final answer)
    """
    global pipeline
    if pipeline is None:
        return JSONResponse({"detail": "Pipeline not initialized"}, status_code=503)

    question = body.query.strip()
    if not question:
        return JSONResponse({"detail": "No query provided"}, status_code=400)

    confidence_threshold = max(0.0, min(1.0, body.confidence_threshold))
    max_hops = max(1, min(body.max_hops, 20))

    retrieval_mode = body.retrieval_mode if body.retrieval_mode in ("hybrid", "graph_only") else "hybrid"

    query_overrides = {"n": body.n, "k": body.k, "M": body.M, "L": body.L}


    async def event_generator():
        event_queue: asyncio.Queue = asyncio.Queue()


        async def _on_event(event: dict):
            await event_queue.put(event)


        async def _run_pipeline():
            try:
                answer, trace = await pipeline.query_progressive(
                    question=question,
                    confidence_threshold=confidence_threshold,
                    max_hops=max_hops,
                    on_event=_on_event,
                    retrieval_mode=retrieval_mode,
                    **query_overrides,
                )
                # Send final complete response
                await event_queue.put({
                    "event": "complete",
                    "answer": answer,
                    "trace": trace,
                })
            except Exception as exc:
                logger.error(f"Progressive query error: {exc}\n{traceback.format_exc()}")
                await event_queue.put({
                    "event": "error",
                    "message": str(exc),
                })


        task = asyncio.create_task(_run_pipeline())


        try:
            while True:
                event = await event_queue.get()
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event.get("event") in ("complete", "error"):
                    break
        finally:
            if not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass


    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# -- Stats ---------------------------------------------------------------------


@router.get("/stats")
async def stats():
    """Return current pipeline statistics from Neo4j, pgvector, and Redis."""
    if pipeline is None:
        return JSONResponse({"status": "not_initialized"})
    try:
        return JSONResponse(await pipeline.get_stats_async())
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


# -- Clear All Data ------------------------------------------------------------


@router.post("/clear")
async def clear_all():
    """Wipe ALL data from Neo4j, pgvector, and Redis."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)
    try:
        await pipeline.clear_all()
        return {"status": "ok", "message": "All data cleared from Neo4j, pgvector, and Redis"}
    except Exception as e:
        logger.error(f"Clear error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


# -- Clear individual databases -----------------------------------------------


@router.post("/clear/neo4j")
async def clear_neo4j():
    """Clear only the Neo4j graph. pgvector and Redis data are preserved."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)
    try:
        await asyncio.wait_for(pipeline.neo4j.clear_graph(), timeout=30)
        pipeline.kg = None  # Invalidate cached KG
        neo4j_stats = await pipeline.neo4j.graph_stats()
        return {"status": "ok", "message": "Neo4j graph cleared", "neo4j": neo4j_stats}
    except asyncio.TimeoutError:
        return JSONResponse({"error": "Neo4j clear timed out (30s)"}, status_code=504)
    except Exception as e:
        logger.error(f"Neo4j clear error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/clear/postgres")
async def clear_postgres():
    """Drop all adt_KAG pgvector tables. Neo4j and Redis data are preserved."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)
    try:
        dropped = []
        for name, vdb in [("triplets", pipeline.triplet_vdb), ("passages", pipeline.passage_vdb)]:
            try:
                await asyncio.wait_for(vdb.drop(), timeout=10)
                dropped.append(vdb._table_name)
            except asyncio.TimeoutError:
                logger.warning(f"Drop '{name}' timed out")
            except Exception as e:
                logger.warning(f"Drop '{name}' error: {e}")
        pipeline.kg = None
        return {"status": "ok", "message": "pgvector tables dropped", "dropped_tables": dropped}
    except Exception as e:
        logger.error(f"Postgres clear error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.post("/clear/redis")
async def clear_redis_endpoint():
    """Flush all adt_KAG kv:* hashes from Redis. Neo4j and pgvector data are preserved."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)
    try:
        pipeline.redis_store.flush()
        pipeline.kg = None
        return {"status": "ok", "message": "Redis adt_KAG hashes cleared"}
    except Exception as e:
        logger.error(f"Redis clear error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


# -- Graph Visualization (colored paths for explainability) -------------------


@router.get("/query/graph")
async def query_graph():
    """Return the KG subgraph used in the last query as Cytoscape.js JSON."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)


    try:
        graph_data = await pipeline.get_graph_data()
        return JSONResponse(graph_data)
    except (ConnectionError, OSError) as e:
        logger.warning(f"Neo4j connection issue during graph viz: {e}")
        return JSONResponse(
            {"error": "Neo4j is starting up or unavailable. Please wait a moment and try again."},
            status_code=503,
        )
    except Exception as e:
        logger.error(f"Graph viz error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/graph/full")
async def full_graph():
    """Return the entire persisted adt_KAG graph as Cytoscape.js JSON."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)

    try:
        graph_data = await pipeline.get_full_graph_data()
        return JSONResponse(graph_data)
    except (ConnectionError, OSError) as e:
        logger.warning(f"Full graph error due to Neo4j connection issue: {e}")
        return JSONResponse(
            {"error": "Neo4j is starting up or unavailable. Please wait a moment and try again."},
            status_code=503,
        )
    except Exception as e:
        logger.error(f"Full graph error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


@router.get("/query/reasoning-paths")
async def query_reasoning_paths():
    """Return the reasoning paths used by LLM, colored per-HyperNode."""
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)

    try:
        data = await pipeline.get_reasoning_paths_graph()
        return JSONResponse(data)
    except Exception as e:
        logger.error(f"Reasoning paths error: {e}\n{traceback.format_exc()}")
        return JSONResponse({"error": str(e)}, status_code=500)


# -- Downloadable Trace File --------------------------------------------------


@router.get("/query/trace-download")
async def trace_download():
    """
    Generate a downloadable .txt file containing the full HyperNode iteration
    history from the last query: seed HyperNodes, each expansion hop with all
    H values, distances, candidate counts, and the final H_final.
    """
    if not pipeline:
        return JSONResponse({"error": "Pipeline not initialized"}, status_code=503)


    trace = pipeline._last_query_trace
    if not trace:
        return JSONResponse({"error": "No query executed yet"}, status_code=404)


    # Detect mode
    mode = trace.get("mode", "standard")


    if mode == "progressive":
        lines = _build_progressive_trace_text(trace)
    elif mode == "parallel":
        lines = _build_parallel_trace_text(trace)
    else:
        lines = _build_standard_trace_text(trace)


    content = "\n".join(lines)


    return JSONResponse(
        content={"text": content, "filename": "adt_kag_trace.txt"},
        media_type="application/json",
    )


def _build_standard_trace_text(trace: dict) -> list:
    """Build trace text lines for standard (non-parallel) query mode."""
    p2 = trace.get("phase2", {})
    history = p2.get("iteration_history", [])
    config = trace.get("config", {})


    lines = []
    lines.append("=" * 80)
    lines.append("adt_KAG - HyperNode Expansion Trace")
    lines.append("=" * 80)
    lines.append(f"Query : {trace.get('query', 'N/A')}")
    lines.append(f"Config: N={config.get('N')}, n={config.get('n')}, k={config.get('k')}, "
                 f"M={config.get('M')}, naive_chunks={config.get('naive_chunks', config.get('L'))}")
    lines.append(f"Phase II time: {p2.get('time_seconds', '?')}s")
    lines.append(f"Final HyperNode count: {p2.get('num_final_hypernodes', 0)}")
    num_final = p2.get('num_final_hypernodes', 0)
    beam_k = config.get('k', 50)
    if num_final < beam_k:
        lines.append(f"Note: {num_final} < k={beam_k} because only {num_final} unique candidate")
        lines.append(f"      HyperNodes were generated from the local N-hop subgraph.")
        lines.append(f"      Beam size k is an upper bound; the actual count depends on")
        lines.append(f"      the subgraph connectivity around seed entities.")
    lines.append("")


    for step_data in history:
        lines.append("-" * 80)
        lines.append(f"  {step_data.get('label', step_data.get('step', '?'))}")
        lines.append(f"  Count: {step_data.get('count', '?')}")
        if "candidates_before_pruning" in step_data:
            lines.append(f"  Candidates before pruning: {step_data['candidates_before_pruning']}")
        if "best_distance" in step_data:
            lines.append(f"  Best distance to query: {step_data['best_distance']}")
        lines.append("-" * 80)


        for i, hn in enumerate(step_data.get("hypernodes", []), 1):
            lines.append(f"  [{i}] similarity={hn.get('distance_to_query', '?')}")
            for t in hn.get("triplets", []):
                lines.append(f"      • {t}")
            lines.append("")


    # H_final summary section
    if history:
        last_step = history[-1]
        lines.append("=" * 80)
        lines.append("H_final — Final HyperNode Reasoning Paths")
        lines.append("=" * 80)
        hfinal_hypernodes = last_step.get("hypernodes", [])
        lines.append(f"  Total paths: {len(hfinal_hypernodes)}")
        lines.append("")
        # Collect unique triplets in hypernode similarity order (lowest distance first)
        seen_t: set = set()
        ordered_triplets: list = []
        for hn in hfinal_hypernodes:  # already sorted by distance_to_query descending
            for t in hn.get("triplets", []):
                if t not in seen_t:
                    seen_t.add(t)
                    ordered_triplets.append(t)
        lines.append(f"  Unique triplets in H_final: {len(ordered_triplets)}")
        for t in ordered_triplets:
            lines.append(f"    • {t}")
        lines.append("")


    # Also append Phase III passage info if available
    p3 = trace.get("phase3", {})
    passages = p3.get("passages", [])
    if passages:
        lines.append("=" * 80)
        lines.append("Phase III — Retrieved Passages")
        lines.append("=" * 80)
        for i, p in enumerate(passages, 1):
            lines.append(f"  [{i}] source={p.get('source', '?')}  score={p.get('score', '?')}")
            lines.append(f"      {p.get('content_preview', '')}")
            lines.append("")


    # Generation
    gen = trace.get("generation", {})
    lines.append("=" * 80)
    lines.append("Answer Generation")
    lines.append("=" * 80)
    lines.append(f"  Generation time: {gen.get('time_seconds', '?')}s")
    lines.append(f"  Context length : {gen.get('context_length', '?')} chars")
    lines.append(f"  Total time     : {trace.get('total_time_seconds', '?')}s")
    lines.append("")


    return lines


def _build_parallel_trace_text(trace: dict) -> list:
    """Build trace text lines for parallel multi-hop query mode."""
    config = trace.get("config", {})
    winner = trace.get("winning_thread", {})
    thread_results = trace.get("thread_results", [])


    lines = []
    lines.append("=" * 80)
    lines.append("adt_KAG - Parallel Multi-Hop Retrieval Trace")
    lines.append("=" * 80)
    lines.append(f"Query : {trace.get('query', 'N/A')}")
    lines.append(f"Config: threads={config.get('threads')}, "
                 f"confidence_threshold={config.get('confidence_threshold')}")
    lines.append(f"        n={config.get('n')}, k={config.get('k')}, "
                 f"M={config.get('M')}, naive_chunks={config.get('naive_chunks', config.get('L'))}")
    lines.append(f"Device: cpu")
    lines.append(f"Total time: {trace.get('total_time_seconds', '?')}s")
    lines.append("")


    # Winning thread
    lines.append("-" * 80)
    lines.append(f"WINNER: Thread-{winner.get('hops', '?')} "
                 f"(confidence={winner.get('confidence', '?')}, "
                 f"time={winner.get('time_seconds', '?')}s)")
    lines.append("-" * 80)
    lines.append("")


    # All thread results
    lines.append("=" * 80)
    lines.append("Thread Results")
    lines.append("=" * 80)
    for tr in thread_results:
        status_icon = {"done": "✓", "cancelled": "âœ-", "error": "!"}.get(
            tr.get("status", ""), "?"
        )
        lines.append(f"  [{status_icon}] Thread-{tr.get('hops', '?')}: "
                     f"status={tr.get('status', '?')}, "
                     f"confidence={tr.get('confidence', 0):.4f}, "
                     f"time={tr.get('time_seconds', 0):.2f}s")
        preview = tr.get("answer_preview", "")
        if preview:
            lines.append(f"      Answer: {preview[:120]}{'...' if len(preview) > 120 else ''}")
    lines.append("")


    # Winning thread's Phase II / Phase III details
    p2 = trace.get("phase2", {})
    history = p2.get("iteration_history", [])
    if history:
        lines.append("=" * 80)
        lines.append(f"Winning Thread Phase II (Hops={winner.get('hops', '?')})")
        lines.append("=" * 80)
        lines.append(f"  Final HyperNode count: {p2.get('num_final_hypernodes', 0)}")
        lines.append("")
        for step_data in history:
            lines.append(f"  {step_data.get('label', step_data.get('step', '?'))}: "
                        f"count={step_data.get('count', '?')}")


    p3 = trace.get("phase3", {})
    passages = p3.get("passages", [])
    if passages:
        lines.append("")
        lines.append("=" * 80)
        lines.append("Winning Thread Phase III — Retrieved Passages")
        lines.append("=" * 80)
        for i, p in enumerate(passages, 1):
            lines.append(f"  [{i}] source={p.get('source', '?')}  score={p.get('score', '?')}")
            lines.append(f"      {p.get('content_preview', '')}")
            lines.append("")


    gen = trace.get("generation", {})
    lines.append("=" * 80)
    lines.append("Answer Generation")
    lines.append("=" * 80)
    lines.append(f"  Context length : {gen.get('context_length', '?')} chars")
    lines.append(f"  Total time     : {trace.get('total_time_seconds', '?')}s")
    lines.append("")


    return lines


def _build_progressive_trace_text(trace: dict) -> list:
    """Build trace text lines for progressive multi-hop query mode.


    Shows full per-hop HyperNode expansion: H1, H2, ..., H_final for
    every scored hop, plus its Phase III passages.
    """
    config = trace.get("config", {})
    winner = trace.get("winning_hop", {})
    hop_results = trace.get("hop_results", [])
    retrieval_mode = config.get("retrieval_mode", "hybrid")


    lines = []
    lines.append("=" * 80)
    lines.append("adt_KAG - Progressive Multi-Hop Retrieval Trace")
    lines.append("=" * 80)
    lines.append(f"Query          : {trace.get('query', 'N/A')}")
    lines.append(f"Retrieval mode : {retrieval_mode}")
    lines.append(f"Config         : confidence_threshold={config.get('confidence_threshold')}, "
                 f"max_hops={config.get('max_hops')}")
    lines.append(f"               : n={config.get('n')}, k={config.get('k')}, "
                 f"M={config.get('M')}, naive_chunks={config.get('naive_chunks', config.get('L'))}")
    lines.append(f"Device         : cpu")
    lines.append(f"Hops completed : {trace.get('hops_completed', '?')}")
    lines.append(f"First scoring  : {trace.get('timing', {}).get('time_to_first_hop_scoring_seconds', '?')}s from query start")
    setup = trace.get("timing", {}).get("setup", {})
    if setup:
        lines.append(
            "Setup breakdown: "
            f"embed={setup.get('embed_query_seconds', '?')}s, "
            f"seed_lookup={setup.get('seed_lookup_seconds', '?')}s, "
            f"subgraph={setup.get('subgraph_seconds', '?')}s "
            f"({setup.get('subgraph_source', '?')}), "
            f"seed_scoring={setup.get('seed_scoring_seconds', '?')}s"
        )
    lines.append(f"Total time     : {trace.get('total_time_seconds', '?')}s")
    lines.append("")


    # -- Winner summary ------------------------------------------------
    met = winner.get("met_threshold", False)
    lines.append("=" * 80)
    lines.append(f"BEST HOP: Hop-{winner.get('hop', '?')}  |  "
                 f"confidence={winner.get('confidence', '?')}  |  "
                 f"met_threshold={met}  |  "
                 f"time={winner.get('time_seconds', '?')}s")
    lines.append("=" * 80)
    lines.append("")


    # -- Summary table of all hops -------------------------------------
    lines.append("Hop Summary")
    lines.append("-" * 80)
    for hr in hop_results:
        status_icon = {"done": "[OK]", "cancelled": "[--]", "error": "[!!]"}.get(
            hr.get("status", ""), "[??]"
        )
        is_winner = hr.get("hop") == winner.get("hop")
        marker = " <-- BEST" if is_winner else ""
        lines.append(f"  {status_icon} Hop-{hr.get('hop', '?')}: "
                     f"confidence={hr.get('confidence', 0):.4f}, "
                     f"time={hr.get('time_seconds', 0):.2f}s{marker}")
        preview = hr.get("answer_preview", "")
        if preview:
            lines.append(f"         Answer: {preview[:100]}{'...' if len(preview) > 100 else ''}")
    lines.append("")


    # -- Per-hop full HyperNode expansion detail -----------------------
    lines.append("=" * 80)
    lines.append("Full HyperNode Expansion Per Hop  (H1 -> H2 -> ... -> H_final)")
    lines.append("=" * 80)


    prev_steps_shown = 0
    for hr in hop_results:


        hop_num = hr.get("hop", "?")


        status = hr.get("status", "unknown")


        is_winner = hop_num == winner.get("hop")


        winner_tag = "  *** WINNING HOP ***" if is_winner else ""


        lines.append("")


        lines.append("#" * 80)


        lines.append(f"## Hop {hop_num}  |  status={status}  "


                     f"|  confidence={hr.get('confidence', 0):.4f}{winner_tag}")


        lines.append("#" * 80)


        iteration_history = hr.get("iteration_history", [])
        # Only show NEW steps for this hop (avoid duplicating prior hops)
        new_steps = iteration_history[prev_steps_shown:]
        prev_steps_shown = len(iteration_history)
        if not new_steps:
            lines.append("  (No new iteration steps for this hop)")
        else:
            for step in new_steps:
                label = step.get("label", step.get("step", "?"))
                count = step.get("count", "?")
                lines.append("")
                lines.append("-" * 76)
                lines.append(f"  {label}")
                lines.append(f"  HyperNodes: {count}")
                if "candidates_before_pruning" in step:
                    lines.append(f"  Candidates before pruning: {step['candidates_before_pruning']}")
                if "best_distance" in step:
                    lines.append(f"  Best distance to query: {step['best_distance']}")
                lines.append("-" * 76)


                for i, hn in enumerate(step.get("hypernodes", []), 1):
                    lines.append(f"  [{i:3d}] similarity={hn.get('distance_to_query', '?')}")
                    for t in hn.get("triplets", []):
                        lines.append(f"         • {t}")


            # Label the final step as H_final explicitly
            final_step = iteration_history[-1]
            seen_t_hop: set = set()
            ordered_triplets_hop: list = []
            for hn in final_step.get("hypernodes", []):  # sorted by distance_to_query descending
                for t in hn.get("triplets", []):
                    if t not in seen_t_hop:
                        seen_t_hop.add(t)
                        ordered_triplets_hop.append(t)
            lines.append("")
            lines.append(f"  >> H_final (Hop {hop_num}) — {len(ordered_triplets_hop)} unique triplets:")
            for t in ordered_triplets_hop:
                lines.append(f"       • {t}")


        # Phase III passages for this hop
        passages = hr.get("phase3_passages", [])
        if passages:
            lines.append("")
            lines.append(f"  Phase III Passages (Hop {hop_num}):")
            for i, p in enumerate(passages, 1):
                lines.append(f"    [{i}] source={p.get('source', '?')}  "
                             f"score={p.get('score', '?')}")
                lines.append(f"        {p.get('content_preview', '')}")
        elif retrieval_mode == "graph_only":
            lines.append("")
            lines.append(f"  Phase III Passages: skipped (retrieval_mode=graph_only)")


    # -- Generation summary --------------------------------------------
    gen = trace.get("generation", {})
    lines.append("")
    lines.append("=" * 80)
    lines.append("Answer Generation")
    lines.append("=" * 80)
    lines.append(f"  Context length : {gen.get('context_length', '?')} chars")
    lines.append(f"  Total time     : {trace.get('total_time_seconds', '?')}s")
    lines.append("")


    return lines


# -- Shutdown -----------------------------------------------------------------


@router.post("/shutdown")
async def shutdown():
    """Graceful shutdown: close connections (data preserved) then exit."""
    if pipeline is not None:
        try:
            await pipeline.close()
        except Exception as e:
            logger.warning(f"Shutdown error: {e}")
    asyncio.get_event_loop().call_later(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM))
    return {"status": "shutting_down", "data": "preserved"}

###############################################################################
# Register router with the app for this set of KAG Offerings. 
###############################################################################
app.include_router(router)

# -- Patch OpenAPI schema so Swagger UI shows a file picker for /upload/files --
_original_openapi = app.openapi

def _patched_openapi():
    schema = _original_openapi()
    body_schema = (
        schema.get("components", {})
        .get("schemas", {})
        .get("Body_upload_files_upload_files_post", {})
    )
    files_items = body_schema.get("properties", {}).get("files", {}).get("items", {})
    if files_items:
        files_items["format"] = "binary"
        files_items.pop("contentMediaType", None)
    return schema

app.openapi = _patched_openapi

# ═══════════════════════════════════════════════════════════════════════════════
#  Direct run
# ═══════════════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    import uvicorn

    port = int(get_kag_settings().port)
    print(f"\n  adt_KAG server starting -> http://localhost:{port}\n")
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
