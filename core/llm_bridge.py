"""
core/llm_bridge.py  –  LLM & Embedding Bridge (ADT Gateway Pattern)
====================================================================
Single source of truth for all LLM and embedding calls in adt_KAG.

Aligned with the RAG example's patterns:
  - LLM:       framework.app.gateways.llm_adapter_stream.construct_llm()
               with singleton caching (like RAG's LLMNode)
  - Embedding: Direct google.generativeai SDK calls (like RAG's direct
               provider approach), with token-aware batching, retry
               with exponential backoff + jitter, and metrics tracking.
"""
from __future__ import annotations
import asyncio
import logging
import os
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from core.config import get_kag_settings

logger = logging.getLogger("adt_KAG")

# -- Global concurrency controls -----------------------------------------------
# Semaphores prevent flooding the API with too many simultaneous requests,
# which is the primary cause of 429 Resource Exhausted errors.

def _get_max_embedding_concurrency() -> int:
    try:
        return max(1, min(int(get_kag_settings().embedding_max_concurrency), 20))
    except (TypeError, ValueError):
        return 5

def _get_max_llm_concurrency() -> int:
    try:
        return max(1, min(int(get_kag_settings().llm_max_concurrency), 10))
    except (TypeError, ValueError):
        return 6

_embedding_semaphore: Optional[asyncio.Semaphore] = None
_llm_semaphore: Optional[asyncio.Semaphore] = None

def _get_embedding_semaphore() -> asyncio.Semaphore:
    global _embedding_semaphore
    if _embedding_semaphore is None:
        _embedding_semaphore = asyncio.Semaphore(_get_max_embedding_concurrency())
    return _embedding_semaphore

def _get_llm_semaphore() -> asyncio.Semaphore:
    global _llm_semaphore
    if _llm_semaphore is None:
        _llm_semaphore = asyncio.Semaphore(_get_max_llm_concurrency())
    return _llm_semaphore

# -- Load .env early ----------------------------------------------------------
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ENV_PATH = os.path.join(_PROJECT_ROOT, ".env")
if os.path.exists(_ENV_PATH):
    try:
        from dotenv import load_dotenv
        load_dotenv(_ENV_PATH, override=True)
    except ImportError:
        pass


# ===========================================================================
#  Config helpers
# ===========================================================================
class _EnvConfig:
    """Fallback config reading directly from environment variables."""
    @property
    def model_provider(self):
        cfg = get_kag_settings()
        return cfg.model_provider or cfg.default_llm_provider
    @property
    def default_llm_provider(self):
        return get_kag_settings().default_llm_provider
    @property
    def model_name(self):
        return get_kag_settings().model_name
    @property
    def google_api_key(self):
        return get_kag_settings().google_api_key
    @property
    def model_project_id(self):
        return get_kag_settings().model_project_id
    @property
    def model_location(self):
        return get_kag_settings().model_location
    @property
    def model_service_account_json(self):
        return get_kag_settings().model_service_account_json
    @property
    def openai_api_key(self):
        return get_kag_settings().openai_api_key
    @property
    def anthropic_api_key(self):
        return get_kag_settings().anthropic_api_key


_env_config_instance = None


def _config():
    """Return config — uses adt_core if available, otherwise reads env vars."""
    global _env_config_instance
    try:
        from adt_core.configs.config import get_config
        return get_config()
    except (ImportError, ModuleNotFoundError):
        if _env_config_instance is None:
            _env_config_instance = _EnvConfig()
        return _env_config_instance


_gateway_ready = False


def _ensure_gateway():
    """Initialize the ADT LLM gateway exactly once (non-blocking, 5s timeout)."""
    global _gateway_ready
    if not _gateway_ready:
        try:
            import concurrent.futures
            from adt_core.llms import initialize_gateway
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(initialize_gateway)
                future.result(timeout=30)
        except (ImportError, ModuleNotFoundError):
            logger.debug("adt_core not installed — skipping gateway init")
        except Exception as e:
            logger.debug(f"Gateway init skipped (timeout/error): {e}")
        _gateway_ready = True


# ===========================================================================
#  Embedding Metrics  (matches RAG's EmbeddingMetrics)
# ===========================================================================
@dataclass
class EmbeddingMetrics:
    """Tracks performance metrics for embedding operations."""
    total_texts: int = 0
    successful_embeddings: int = 0
    failed_embeddings: int = 0
    total_batches: int = 0
    failed_batches: int = 0
    total_latency_ms: float = 0.0
    retry_count: int = 0

    def add_batch_metrics(self, batch_size: int, latency_ms: float,
                          success: bool = True, retries: int = 0) -> None:
        self.total_batches += 1
        self.total_latency_ms += latency_ms
        self.retry_count += retries
        if success:
            self.successful_embeddings += batch_size
        else:
            self.failed_embeddings += batch_size
            self.failed_batches += 1

    def get_average_latency_ms(self) -> float:
        return self.total_latency_ms / self.total_batches if self.total_batches > 0 else 0.0


# ===========================================================================
#  LLM Metrics Accumulator — per-request, per-document, model-aware tracking
# ===========================================================================
import contextvars
from contextlib import contextmanager


@dataclass
class DocMetrics:
    """Per-document LLM + embedding usage during a single ingestion job."""
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    llm_cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_texts: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    nodes: int = 0          # entities extracted from this document
    edges: int = 0          # triplets (relationships) extracted from this document

    @property
    def total_cost_usd(self) -> float:
        return self.llm_cost_usd + self.embedding_cost_usd


@dataclass
class LLMMetricsAccumulator:
    """Accumulates LLM and embedding usage for a single ingestion job.

    Holds job-wide totals *and* a per-document breakdown (``per_doc``). Each LLM
    or embedding call attributes its usage to the document set as the current
    tracking context via :func:`track_document`; calls made outside any document
    context (the global denoise/build phase) land only in the job-wide totals.
    Cost is computed per call with the model that call actually used, so the
    figures are inherently model-aware.
    """
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    embedding_calls: int = 0
    embedding_texts: int = 0
    embedding_tokens: int = 0
    embedding_cost_usd: float = 0.0
    per_doc: "OrderedDict[str, DocMetrics]" = field(default_factory=OrderedDict)
    models_used: set = field(default_factory=set)
    embedding_models_used: set = field(default_factory=set)

    def doc(self, doc_id: str) -> DocMetrics:
        """Return (creating if needed) the per-document bucket for ``doc_id``."""
        dm = self.per_doc.get(doc_id)
        if dm is None:
            dm = DocMetrics()
            self.per_doc[doc_id] = dm
        return dm

    @property
    def total_cost_usd(self) -> float:
        return self.cost_usd + self.embedding_cost_usd


_llm_metrics_ctx: contextvars.ContextVar[Optional[LLMMetricsAccumulator]] = \
    contextvars.ContextVar("_llm_metrics_ctx", default=None)
_current_doc_id: contextvars.ContextVar[Optional[str]] = \
    contextvars.ContextVar("_current_doc_id", default=None)


def start_llm_metrics_tracking() -> LLMMetricsAccumulator:
    """Create a fresh accumulator for the current async task tree and return it."""
    acc = LLMMetricsAccumulator()
    _llm_metrics_ctx.set(acc)
    return acc


def get_current_llm_metrics() -> Optional[LLMMetricsAccumulator]:
    """Return the active accumulator for the current task, or None if not tracking."""
    return _llm_metrics_ctx.get()


@contextmanager
def track_document(doc_id: str):
    """Attribute every LLM/embedding call made inside this block to ``doc_id``.

    Safe to use inside an ``asyncio.gather`` coroutine: each task runs in its own
    copy of the context, so per-document attribution stays isolated even while
    several documents' passages are extracted concurrently.
    """
    token = _current_doc_id.set(doc_id)
    try:
        yield
    finally:
        _current_doc_id.reset(token)


def record_doc_graph_counts(doc_id: str, nodes: int, edges: int) -> None:
    """Record the node (entity) / edge (triplet) counts extracted for a document."""
    acc = _llm_metrics_ctx.get()
    if acc is not None:
        dm = acc.doc(doc_id)
        dm.nodes = nodes
        dm.edges = edges


def _normalize_model_key(model: str) -> str:
    """Strip provider prefix and 'models/' prefix for price-table lookup.

    e.g. 'google_genai/gemini-2.5-flash' -> 'gemini-2.5-flash'
         'models/text-embedding-005'      -> 'text-embedding-005'
    """
    m = model.strip().lower()
    if "/" in m:
        m = m.split("/")[-1]
    return m


# Built-in fallback price table — USD per 1,000,000 tokens as (input, output).
# Used when `tokencost` is unavailable or doesn't know a model, so cost is still
# non-zero and model-aware. Embedding models are billed on input tokens only.
# Override/extend via the ADT_KAG_PRICE_OVERRIDES env var (JSON:
#   {"model-key": [input_per_million, output_per_million], ...}).
_PRICE_TABLE_PER_M: dict = {
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    # Embeddings (input-only pricing)
    "text-embedding-005": (0.10, 0.0),
    "text-embedding-004": (0.10, 0.0),
    "gemini-embedding-001": (0.15, 0.0),
}


def _load_price_overrides() -> dict:
    raw = (get_kag_settings().adt_kag_price_overrides or "").strip()
    if not raw:
        return {}
    try:
        import json
        data = json.loads(raw)
        return {str(k).lower(): tuple(v) for k, v in data.items()}
    except Exception as exc:
        logger.warning("Could not parse ADT_KAG_PRICE_OVERRIDES: %s", exc)
        return {}


def _lookup_price(model_key: str) -> Optional[tuple]:
    table = {**_PRICE_TABLE_PER_M, **_load_price_overrides()}
    if model_key in table:
        return table[model_key]
    # Longest-prefix match so 'gemini-2.5-flash-lite-preview' beats 'gemini-2.5-flash'
    for key in sorted(table, key=len, reverse=True):
        if model_key.startswith(key):
            return table[key]
    return None


def _compute_cost_from_tokens(model: str, in_tok: int, out_tok: int) -> float:
    """Compute USD cost for ``in_tok``/``out_tok`` against a specific model.

    Tries ``tokencost`` first (authoritative, kept current), then falls back to
    the built-in :data:`_PRICE_TABLE_PER_M` so the figure is still non-zero and
    reflects which model was used for the job.
    """
    model_key = _normalize_model_key(model)
    try:
        from tokencost import calculate_cost_by_tokens
        in_cost = float(calculate_cost_by_tokens(in_tok, model_key, "input"))
        out_cost = float(calculate_cost_by_tokens(out_tok, model_key, "output"))
        # tokencost returns 0 for unknown models — fall through to the table then.
        if in_cost or out_cost or (in_tok == 0 and out_tok == 0):
            return in_cost + out_cost
    except Exception:
        pass
    prices = _lookup_price(model_key)
    if prices is None:
        return 0.0
    in_price, out_price = prices
    return (in_tok * in_price + out_tok * out_price) / 1_000_000.0


# ===========================================================================
#  Embedding — Direct Provider (matches RAG pattern)
# ===========================================================================
_embed_warmup_task: asyncio.Task | None = None
_embed_warmup_task_lock = asyncio.Lock()
_single_text_embedding_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_single_text_embedding_cache_lock = asyncio.Lock()
_embedding_metrics = EmbeddingMetrics()

RETRIEVAL_DOCUMENT_TASK = "RETRIEVAL_DOCUMENT"
RETRIEVAL_QUERY_TASK = "RETRIEVAL_QUERY"


def _normalize_single_text_cache_key(text: str, task_type: str) -> str:
    normalized_text = " ".join(text.split())
    return f"{task_type}::{normalized_text}"


def _get_single_text_embedding_cache_size() -> int:
    try:
        return max(0, min(int(get_kag_settings().query_embedding_cache_size), 512))
    except (TypeError, ValueError):
        return 128


def _get_embedding_retry_count() -> int:
    try:
        return max(1, min(int(get_kag_settings().embedding_request_retries), 5))
    except (TypeError, ValueError):
        return 3


def _get_google_embedding_model() -> str:
    model_name = (get_kag_settings().google_embedding_model or "models/text-embedding-005").strip().strip('"')
    if not model_name:
        return "models/text-embedding-005"
    if not model_name.startswith("models/"):
        return f"models/{model_name}"
    return model_name


def get_embedding_dim() -> int:
    """Return the embedding dimension (768 for text-embedding-005)."""
    return 768


# -- Token-aware batching (from RAG) ------------------------------------------

def _estimate_tokens(text: str) -> int:
    """Conservative token estimate: ~3 chars per token."""
    return len(text) // 3


def _enforce_token_limit(texts: List[str], max_tokens: int = 2048) -> List[str]:
    """Truncate texts exceeding the per-text token limit."""
    processed = []
    for text in texts:
        est = _estimate_tokens(text)
        if est > max_tokens:
            char_limit = max_tokens * 3
            truncated = text[:char_limit]
            logger.warning("Text truncated from ~%d to %d tokens", est, max_tokens)
            processed.append(truncated)
        else:
            processed.append(text)
    return processed


def _create_token_aware_batches(texts: List[str],
                                max_tokens_per_batch: int = 15_000,
                                max_texts_per_batch: int = 250) -> List[List[str]]:
    """Split texts into batches respecting both a cumulative token limit
    and a maximum text count per batch (Vertex AI API limit).

    Matches RAG example's DEFAULT_BATCH_SIZE = 100.
    """
    batches: List[List[str]] = []
    current_batch: List[str] = []
    current_tokens = 0

    for text in texts:
        est = _estimate_tokens(text)
        if est > max_tokens_per_batch:
            if current_batch:
                batches.append(current_batch)
                current_batch = []
                current_tokens = 0
            batches.append([text])
            continue
        if (current_tokens + est > max_tokens_per_batch
                or len(current_batch) >= max_texts_per_batch):
            batches.append(current_batch)
            current_batch = [text]
            current_tokens = est
        else:
            current_batch.append(text)
            current_tokens += est

    if current_batch:
        batches.append(current_batch)
    return batches


# -- Direct provider embedding (matches RAG) -----------------------------------

_genai_client = None
_genai_client_lock = asyncio.Lock()


async def _get_genai_client():
    """Return a cached google.genai Client (lazy singleton)."""
    global _genai_client
    if _genai_client is not None:
        return _genai_client

    async with _genai_client_lock:
        if _genai_client is not None:
            return _genai_client

        cfg = _config()
        google_key = (cfg.google_api_key or "").strip().strip('"')
        project_id = (cfg.model_project_id or "").strip().strip('"')
        location = (getattr(cfg, "model_location", "") or get_kag_settings().model_location).strip().strip('"')

        from google import genai

        if google_key:
            _genai_client = genai.Client(api_key=google_key)
        elif project_id:
            _genai_client = genai.Client(
                vertexai=True, project=project_id, location=location,
            )
        else:
            raise RuntimeError(
                "Google embedding requires GOOGLE_API_KEY or MODEL_PROJECT_ID. "
                "Set one in your .env file."
            )
        logger.info("Google GenAI SDK client initialized for embeddings")
        return _genai_client


def _get_embed_model_name() -> str:
    """Return the model name appropriate for the provider."""
    raw = _get_google_embedding_model()
    # google.genai Client with vertexai=True requires bare name (no models/ prefix)
    cfg = _config()
    google_key = (cfg.google_api_key or "").strip().strip('"')
    if not google_key and raw.startswith("models/"):
        return raw[len("models/"):]
    return raw


async def _generate_embeddings_direct(
    texts: List[str],
    model: str,
    task_type: str,
) -> List[List[float]]:
    """Generate embeddings via native async google.genai SDK call."""
    client = await _get_genai_client()
    result = await client.aio.models.embed_content(
        model=model,
        contents=texts,
        config={"task_type": task_type.upper()},
    )
    return [e.values for e in result.embeddings]


# -- Retry with exponential backoff + jitter (from RAG) ------------------------

async def _generate_with_retry(
    texts: List[str],
    model: str,
    task_type: str,
    max_retries: int,
    backoff_base: float = 2.0,
    sem: Optional[asyncio.Semaphore] = None,
) -> List[List[float]]:
    """Execute embedding call with retry + jitter (matching RAG pattern).

    When *sem* is provided, the concurrency slot is held ONLY for the network
    call, so a retry's backoff sleep does not starve other in-flight batches.
    """
    import contextlib

    for attempt in range(max_retries):
        try:
            t0 = time.time()
            _slot = sem if sem is not None else contextlib.nullcontext()
            async with _slot:
                embeddings = await _generate_embeddings_direct(texts, model, task_type)
            latency_ms = (time.time() - t0) * 1000
            _embedding_metrics.add_batch_metrics(
                batch_size=len(texts), latency_ms=latency_ms,
                success=True, retries=attempt,
            )
            return embeddings
        except Exception as e:
            logger.warning(f"Embedding batch attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                backoff = backoff_base ** attempt
                backoff *= 0.5 + secrets.SystemRandom().random()  # jitter
                logger.info(f"Retrying after {backoff:.2f}s backoff...")
                await asyncio.sleep(backoff)
            else:
                _embedding_metrics.add_batch_metrics(
                    batch_size=len(texts), latency_ms=0,
                    success=False, retries=attempt,
                )
                raise RuntimeError(
                    f"Embedding failed after {max_retries} attempts: {e}"
                ) from e


async def _do_warm_embedding_model() -> None:
    """Warm the direct provider by generating a test embedding."""
    model = _get_embed_model_name()
    warm_started = time.perf_counter()
    await _generate_embeddings_direct(["warmup document"], model, "retrieval_document")
    document_seconds = time.perf_counter() - warm_started
    query_started = time.perf_counter()
    await _generate_embeddings_direct(["warmup query"], model, "retrieval_query")
    query_seconds = time.perf_counter() - query_started
    logger.info(
        "Embedding model warmed up successfully (document=%.3fs, query=%.3fs)",
        document_seconds, query_seconds,
    )


async def warm_embedding_model():
    """Pre-initialize the embedding model once per process."""
    global _embed_warmup_task

    task = _embed_warmup_task
    if task is None:
        async with _embed_warmup_task_lock:
            task = _embed_warmup_task
            if task is None:
                task = asyncio.create_task(_do_warm_embedding_model())
                _embed_warmup_task = task

    try:
        await asyncio.shield(task)
    except Exception as exc:
        async with _embed_warmup_task_lock:
            if _embed_warmup_task is task:
                _embed_warmup_task = None
        logger.warning(f"Embedding model warm-up failed: {exc}")
        raise


async def embed_texts_async(
    texts: List[str],
    task_type: str = RETRIEVAL_DOCUMENT_TASK,
) -> np.ndarray:
    """
    Generate embeddings via direct google.generativeai SDK.

    Uses token-aware batching, retry with jitter, and LRU cache
    (matching RAG's direct-provider pattern).
    Returns np.ndarray of shape (len(texts), 768).
    """
    if not texts:
        return np.empty((0, 768), dtype="float32")

    # LRU cache for single-text queries
    if len(texts) == 1:
        cache_size = _get_single_text_embedding_cache_size()
        cache_key = _normalize_single_text_cache_key(texts[0], task_type)
        if cache_size > 0:
            async with _single_text_embedding_cache_lock:
                cached = _single_text_embedding_cache.get(cache_key)
                if cached is not None:
                    _single_text_embedding_cache.move_to_end(cache_key)
                    return np.array([cached.copy()], dtype="float32")

    t0 = time.time()
    model = _get_embed_model_name()
    max_retries = _get_embedding_retry_count()

    # Token-aware preparation (from RAG)
    valid_texts = _enforce_token_limit(texts)
    batches = _create_token_aware_batches(valid_texts)

    _embedding_metrics.total_texts += len(valid_texts)

    # Accumulate embedding usage for the current ingestion job (if tracking is
    # active), attributing to the current document when one is in context.
    _acc = _llm_metrics_ctx.get()
    if _acc is not None:
        _embed_model = _get_google_embedding_model()
        _n_calls = len(batches)                       # one API request per batch
        _embed_tokens = sum(_estimate_tokens(t) for t in valid_texts)
        _embed_cost = _compute_cost_from_tokens(_embed_model, _embed_tokens, 0)
        _acc.embedding_calls += _n_calls
        _acc.embedding_texts += len(valid_texts)
        _acc.embedding_tokens += _embed_tokens
        _acc.embedding_cost_usd += _embed_cost
        _acc.embedding_models_used.add(_normalize_model_key(_embed_model))
        _doc_id = _current_doc_id.get()
        if _doc_id is not None:
            _dm = _acc.doc(_doc_id)
            _dm.embedding_calls += _n_calls
            _dm.embedding_texts += len(valid_texts)
            _dm.embedding_tokens += _embed_tokens
            _dm.embedding_cost_usd += _embed_cost

    # Rate-limited batch submissions — semaphore prevents API flooding (429 errors)
    sem = _get_embedding_semaphore()

    async def _rate_limited_batch(batch: List[str]) -> List[List[float]]:
        # Semaphore is acquired inside _generate_with_retry (per network attempt),
        # so backoff sleeps between retries release the slot.
        return await _generate_with_retry(batch, model, task_type, max_retries, sem=sem)

    if len(batches) == 1:
        all_embeddings: List[List[float]] = await _rate_limited_batch(batches[0])
    else:
        batch_results = await asyncio.gather(
            *[_rate_limited_batch(batch) for batch in batches]
        )
        all_embeddings = []
        for batch_result in batch_results:
            all_embeddings.extend(batch_result)

    elapsed = time.time() - t0

    # Update LRU cache for single-text
    if len(texts) == 1:
        cache_size = _get_single_text_embedding_cache_size()
        if cache_size > 0 and all_embeddings:
            cache_key = _normalize_single_text_cache_key(texts[0], task_type)
            async with _single_text_embedding_cache_lock:
                _single_text_embedding_cache[cache_key] = np.array(all_embeddings[0], dtype="float32")
                _single_text_embedding_cache.move_to_end(cache_key)
                while len(_single_text_embedding_cache) > cache_size:
                    _single_text_embedding_cache.popitem(last=False)

    logger.debug(
        f"[Embed] {len(texts)} texts in {elapsed:.3f}s "
        f"(task_type={task_type}, batches={len(batches)})"
    )
    return np.array(all_embeddings, dtype="float32")


async def embed_query_text_async(query: str) -> np.ndarray:
    vectors = await embed_texts_async([query], task_type=RETRIEVAL_QUERY_TASK)
    return vectors[0]


def get_embedding_metrics() -> EmbeddingMetrics:
    """Return the global embedding metrics instance."""
    return _embedding_metrics


# ===========================================================================
#  LLM Chat Completion — framework.app.gateways pattern (like RAG)
# ===========================================================================
_llm_clients: dict = {}        # model_name (or "__default__") -> cached client
_llm_lock = asyncio.Lock()


def get_default_llm_model() -> str:
    """Return the configured default LLM model (used for QA + relation merge)."""
    return (_config().model_name or "gemini-2.5-flash").strip()


def get_entity_extraction_model() -> str:
    """Return the model used for entity/triplet extraction.

    Defaults to ``gemini-2.5-flash-lite`` (cheaper than the default flash model);
    override with the ENTITY_EXTRACTION_MODEL env var.
    """
    return (
        (get_kag_settings().entity_extraction_model or "").strip().strip('"')
        or "gemini-2.5-flash-lite"
    )


def get_embedding_model_label() -> str:
    """Return the embedding model name (normalized for display / pricing)."""
    return _normalize_model_key(_get_google_embedding_model())


async def _construct_llm_via_framework(provider: str, model_name: str):
    """Try using the framework's construct_llm (same as RAG's LLMNode)."""
    try:
        from framework.app.gateways.llm_adapter_stream import construct_llm as fw_construct_llm
        adaptor = await fw_construct_llm(provider, model_name, tools=[])
        logger.info(f"LLM client via framework adaptor: {provider}/{model_name}")
        return adaptor
    except (ImportError, ModuleNotFoundError):
        return None
    except Exception as exc:
        logger.warning(f"Framework construct_llm failed: {exc}")
        return None


def construct_llm(provider: Optional[str] = None, model_name: Optional[str] = None):
    """
    Construct a LangChain ``BaseChatModel`` via the ADT gateway.

    Follows the ADT ``construct_llm`` pattern: tries the ADT gateway first,
    falls back to direct LangChain instantiation.
    """
    cfg = _config()
    provider = provider or (cfg.model_provider or cfg.default_llm_provider or "google_genai").strip().strip('"').lower()
    model_name = model_name or cfg.model_name

    # 1. ADT gateway (primary)
    _ensure_gateway()
    try:
        from adt_core.llms import llm_gateway
        client = llm_gateway.get_client(provider=provider, model_name=model_name)
        client = _apply_llm_output_limit(client, provider)
        client = _apply_llm_output_limit(client, provider)
        logger.info(f"LLM client via ADT gateway: {provider}/{model_name}")
        return client
    except Exception as exc:
        logger.warning(f"ADT gateway get_client failed: {exc}; falling back to direct LangChain")

    # 2. Direct LangChain fallback
    return _build_direct_langchain_client(provider, model_name, cfg)


def _get_llm_client(model_name: Optional[str] = None):
    """Lazily build and cache a LangChain BaseChatModel per model via construct_llm."""
    key = (model_name or "").strip() or "__default__"
    client = _llm_clients.get(key)
    if client is None:
        client = construct_llm(model_name=model_name) if model_name else construct_llm()
        _llm_clients[key] = client
    return client


def _build_direct_langchain_client(provider: str, model_name: str, cfg):
    """Build a LangChain chat model directly."""
    settings = get_kag_settings()
    google_key = (getattr(cfg, "google_api_key", "") or settings.google_api_key).strip().strip('"')
    openai_key = (getattr(cfg, "openai_api_key", "") or settings.openai_api_key).strip().strip('"')
    anthropic_key = (getattr(cfg, "anthropic_api_key", "") or settings.anthropic_api_key).strip().strip('"')
    project_id = (getattr(cfg, "model_project_id", "") or settings.model_project_id).strip().strip('"')
    output_kwargs = _get_llm_output_kwargs(provider)
    output_kwargs = _get_llm_output_kwargs(provider)
    # Google GenAI with API key
    if provider in ("google_genai", "google") and google_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, google_api_key=google_key, **output_kwargs)
        return ChatGoogleGenerativeAI(model=model_name, google_api_key=google_key, **output_kwargs)
    # Google GenAI with ADC
    if provider in ("google_genai", "google") and project_id:
        import google.auth, google.auth.transport.requests
        creds, _ = google.auth.default(scopes=[
            "https://www.googleapis.com/auth/cloud-platform",
            "https://www.googleapis.com/auth/generative-language",
        ])
        creds.refresh(google.auth.transport.requests.Request())
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, credentials=creds, project=project_id, **output_kwargs)
        return ChatGoogleGenerativeAI(model=model_name, credentials=creds, project=project_id, **output_kwargs)
    # OpenAI
    if openai_key:
        from langchain_openai import ChatOpenAI
        oai_model = model_name if "gpt" in model_name.lower() else "gpt-4o-mini"
        return ChatOpenAI(model=oai_model, api_key=openai_key, **output_kwargs)
        return ChatOpenAI(model=oai_model, api_key=openai_key, **output_kwargs)
    # Anthropic
    if anthropic_key:
        from langchain_anthropic import ChatAnthropic
        ant_model = model_name if "claude" in model_name.lower() else "claude-sonnet-4-20250514"
        return ChatAnthropic(model=ant_model, api_key=anthropic_key, **output_kwargs)
        return ChatAnthropic(model=ant_model, api_key=anthropic_key, **output_kwargs)
    raise RuntimeError("No LLM credentials available")


def _get_llm_max_retries() -> int:
    try:
        return max(1, min(int(get_kag_settings().llm_max_retries), 8))
    except (TypeError, ValueError):
        return 4


def _get_llm_max_output_tokens() -> Optional[int]:
    settings = get_kag_settings()
    raw = str(
        settings.adt_kag_max_output_tokens
        if settings.adt_kag_max_output_tokens is not None
        else settings.llm_max_output_tokens
    ).strip()
    try:
        return max(256, min(int(raw), 16384))
    except ValueError:
        logger.warning("Invalid LLM max output tokens value '%s'; using 2048", raw)
        return 2048


def _get_llm_output_kwargs(provider: str) -> dict:
    max_output_tokens = _get_llm_max_output_tokens()
    if not max_output_tokens:
        return {}
    if provider in ("google_genai", "google"):
        return {"max_output_tokens": max_output_tokens}
    return {"max_tokens": max_output_tokens}


def _apply_llm_output_limit(client, provider: str):
    output_kwargs = _get_llm_output_kwargs(provider)
    if not output_kwargs:
        return client
    try:
        return client.bind(**output_kwargs)
    except Exception as exc:
        logger.warning("Could not bind max output tokens on LLM client: %s", exc)
        return client


def _get_llm_invoke_kwargs(model_name: Optional[str] = None) -> dict:
    cfg = _config()
    provider = (cfg.model_provider or cfg.default_llm_provider or "google_genai").strip().strip('"').lower()
    effective_model = (model_name or cfg.model_name or "").strip()
    if provider in ("google_genai", "google") and effective_model.startswith("gemini-2.5"):
        return {"thinking_budget": 0}
    return {}


def _is_rate_limit_error(exc: Exception) -> bool:
    """Detect 429 / resource-exhausted errors across providers."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ("429", "resource exhausted", "rate limit", "quota", "too many requests"))


async def llm_complete(
    prompt: str,
    system_prompt: Optional[str] = None,
    model_name: Optional[str] = None,
    **kwargs,
) -> str:
    """Async LLM completion with concurrency control and 429 retry+backoff.

    ``model_name`` selects the model for this call (e.g. the cheaper extraction
    model); when omitted the configured default model is used. Usage/cost are
    recorded against whichever model actually served the call, so the per-job
    figures are model-aware.
    """
    from langchain_core.messages import SystemMessage, HumanMessage

    sem = _get_llm_semaphore()
    max_retries = _get_llm_max_retries()
    effective_model = (model_name or get_default_llm_model()).strip()
    client_key = (model_name or "").strip() or "__default__"
    messages = []
    if system_prompt:
        messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=prompt))

    for attempt in range(max_retries):
        try:
            # Hold the concurrency slot ONLY for the network call, so a retry's
            # backoff sleep (below) does not starve other in-flight requests.
            async with sem:
                client = _get_llm_client(model_name)
                response = await client.ainvoke(
                    messages, **{**_get_llm_invoke_kwargs(effective_model), **kwargs}
                )
            content = response.content

            # Accumulate usage metrics for the current ingestion job,
            # attributing to the current document when one is in context.
            _acc = _llm_metrics_ctx.get()
            if _acc is not None:
                usage = getattr(response, "usage_metadata", None) or {}
                in_tok = int(usage.get("input_tokens", 0) or 0)
                out_tok = int(usage.get("output_tokens", 0) or 0)
                if not (in_tok or out_tok):
                    in_tok = _estimate_tokens(prompt + (system_prompt or ""))
                    out_tok = _estimate_tokens(content)
                cost = _compute_cost_from_tokens(effective_model, in_tok, out_tok)
                _acc.llm_calls += 1
                _acc.input_tokens += in_tok
                _acc.output_tokens += out_tok
                _acc.cost_usd += cost
                _acc.models_used.add(_normalize_model_key(effective_model))
                _doc_id = _current_doc_id.get()
                if _doc_id is not None:
                    _dm = _acc.doc(_doc_id)
                    _dm.llm_calls += 1
                    _dm.input_tokens += in_tok
                    _dm.output_tokens += out_tok
                    _dm.llm_cost_usd += cost

            return content
        except Exception as exc:
            is_rate_limit = _is_rate_limit_error(exc)
            if attempt < max_retries - 1:
                # Backoff happens OUTSIDE the semaphore (slot already released).
                if is_rate_limit:
                    backoff = (2 ** attempt) * (0.5 + secrets.SystemRandom().random())
                    logger.warning(
                        f"LLM 429/rate-limit on attempt {attempt + 1}/{max_retries}: {exc}. "
                        f"Retrying after {backoff:.1f}s backoff..."
                    )
                    await asyncio.sleep(backoff)
                else:
                    logger.warning(f"LLM call failed on attempt {attempt + 1}/{max_retries}: {exc}. Rebuilding client...")
                    _llm_clients.pop(client_key, None)
                    await asyncio.sleep(0.5)
            else:
                raise RuntimeError(
                    f"LLM call failed after {max_retries} attempts: {exc}"
                ) from exc
    # Unreachable but keeps type checkers happy
    raise RuntimeError("LLM call failed unexpectedly")
