"""
core/metrics_report.py — Ingestion metrics report (file + logs)
================================================================
Turns an :class:`~core.llm_bridge.LLMMetricsAccumulator` into a clean,
human-readable report covering, **per document**:

* nodes (entities) and edges (triplets) extracted
* LLM calls and embedding calls
* LLM input / output tokens and embedding tokens
* model-aware LLM cost, embedding cost, and total cost

…and the **grand totals** across every file in the ingestion (tokens, nodes,
edges, call counts, and total dollars = LLM + embeddings).

The report is written to the file named by the ``INGESTION_METRICS_FILE`` env var
(appended, timestamped — point it at a mounted PVC path in production) and is
mirrored to the application logs: an INFO one-line-per-doc summary plus a full
DEBUG dump of the same report text.

Costs are model-aware because each LLM/embedding call records its cost against
the model that actually served it (extraction at ``ENTITY_EXTRACTION_MODEL``
rates, everything else at ``MODEL_NAME``).
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from core.config import get_kag_settings

from core.llm_bridge import (
    DocMetrics,
    LLMMetricsAccumulator,
    get_default_llm_model,
    get_embedding_model_label,
    get_entity_extraction_model,
)

logger = logging.getLogger("adt_KAG")

_DEFAULT_METRICS_FILE = "ingestion_metrics.log"
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def get_metrics_file_path() -> str:
    """Resolve the configured report file path (absolute).

    Relative paths are resolved against the project root so the location is
    predictable; set ``INGESTION_METRICS_FILE`` to an absolute (PVC) path in
    deployment.
    """
    raw = (get_kag_settings().ingestion_metrics_file or "").strip().strip('"')
    if not raw:
        raw = _DEFAULT_METRICS_FILE
    if not os.path.isabs(raw):
        raw = os.path.join(_PROJECT_ROOT, raw)
    return raw


def _money(value: float) -> str:
    return f"${value:,.6f}"


def _global_bucket(acc: LLMMetricsAccumulator) -> Dict[str, float]:
    """Usage made outside any document context (global denoise + build phase).

    Computed as job totals minus the sum of every per-document bucket, so that
    per-document rows + this global row reconcile exactly to the totals.
    """
    sum_llm_calls = sum(d.llm_calls for d in acc.per_doc.values())
    sum_in = sum(d.input_tokens for d in acc.per_doc.values())
    sum_out = sum(d.output_tokens for d in acc.per_doc.values())
    sum_llm_cost = sum(d.llm_cost_usd for d in acc.per_doc.values())
    sum_emb_calls = sum(d.embedding_calls for d in acc.per_doc.values())
    sum_emb_texts = sum(d.embedding_texts for d in acc.per_doc.values())
    sum_emb_tokens = sum(d.embedding_tokens for d in acc.per_doc.values())
    sum_emb_cost = sum(d.embedding_cost_usd for d in acc.per_doc.values())
    return {
        "llm_calls": max(0, acc.llm_calls - sum_llm_calls),
        "input_tokens": max(0, acc.input_tokens - sum_in),
        "output_tokens": max(0, acc.output_tokens - sum_out),
        "llm_cost_usd": max(0.0, acc.cost_usd - sum_llm_cost),
        "embedding_calls": max(0, acc.embedding_calls - sum_emb_calls),
        "embedding_texts": max(0, acc.embedding_texts - sum_emb_texts),
        "embedding_tokens": max(0, acc.embedding_tokens - sum_emb_tokens),
        "embedding_cost_usd": max(0.0, acc.embedding_cost_usd - sum_emb_cost),
    }


def metrics_to_dict(
    acc: LLMMetricsAccumulator,
    *,
    mode: str = "",
    doc_ids: Optional[List[str]] = None,
    final_nodes: Optional[int] = None,
    final_edges: Optional[int] = None,
) -> Dict[str, Any]:
    """Serialise the accumulator (per-document + totals) for the API response."""
    per_doc: Dict[str, Any] = {}
    for doc_id, d in acc.per_doc.items():
        per_doc[doc_id] = {
            "nodes_extracted": d.nodes,
            "edges_extracted": d.edges,
            "llm_calls": d.llm_calls,
            "llm_input_tokens": d.input_tokens,
            "llm_output_tokens": d.output_tokens,
            "embedding_calls": d.embedding_calls,
            "embedding_texts": d.embedding_texts,
            "embedding_tokens": d.embedding_tokens,
            "llm_cost_usd": round(d.llm_cost_usd, 6),
            "embedding_cost_usd": round(d.embedding_cost_usd, 6),
            "total_cost_usd": round(d.total_cost_usd, 6),
        }
    sum_nodes = sum(d.nodes for d in acc.per_doc.values())
    sum_edges = sum(d.edges for d in acc.per_doc.values())
    return {
        "mode": mode,
        "models": {
            "extraction": get_entity_extraction_model(),
            "default_llm": get_default_llm_model(),
            "embedding": get_embedding_model_label(),
            "llm_models_used": sorted(acc.models_used),
            "embedding_models_used": sorted(acc.embedding_models_used),
        },
        "per_document": per_doc,
        "global_phase": _global_bucket(acc),
        "totals": {
            "documents": len(doc_ids) if doc_ids is not None else len(acc.per_doc),
            "nodes_final": final_nodes if final_nodes is not None else sum_nodes,
            "edges_final": final_edges if final_edges is not None else sum_edges,
            "nodes_extracted_sum": sum_nodes,
            "edges_extracted_sum": sum_edges,
            "llm_calls": acc.llm_calls,
            "embedding_calls": acc.embedding_calls,
            "llm_input_tokens": acc.input_tokens,
            "llm_output_tokens": acc.output_tokens,
            "embedding_tokens": acc.embedding_tokens,
            "llm_cost_usd": round(acc.cost_usd, 6),
            "embedding_cost_usd": round(acc.embedding_cost_usd, 6),
            "total_cost_usd": round(acc.total_cost_usd, 6),
        },
    }


def build_report_text(
    acc: LLMMetricsAccumulator,
    *,
    mode: str = "",
    doc_ids: Optional[List[str]] = None,
    final_nodes: Optional[int] = None,
    final_edges: Optional[int] = None,
    elapsed_seconds: Optional[float] = None,
    job_label: str = "",
) -> str:
    """Render the full human-readable ingestion metrics report."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    sep = "=" * 78
    sub = "-" * 78
    lines: List[str] = []
    lines.append(sep)
    lines.append("  INGESTION METRICS REPORT")
    lines.append(sep)
    lines.append(f"  Timestamp        : {ts}")
    if job_label:
        lines.append(f"  Job              : {job_label}")
    if mode:
        lines.append(f"  Mode             : {mode}")
    if elapsed_seconds is not None:
        lines.append(f"  Elapsed          : {elapsed_seconds:.2f}s")
    lines.append(f"  Documents        : {len(doc_ids) if doc_ids is not None else len(acc.per_doc)}")
    lines.append(f"  Extraction model : {get_entity_extraction_model()}")
    lines.append(f"  Default LLM model: {get_default_llm_model()}")
    lines.append(f"  Embedding model  : {get_embedding_model_label()}")
    if acc.models_used:
        lines.append(f"  LLM models used  : {', '.join(sorted(acc.models_used))}")
    lines.append("")

    # ── Per-document breakdown ────────────────────────────────────────────────
    lines.append("  PER-DOCUMENT BREAKDOWN")
    lines.append(sub)
    ordered_ids = doc_ids if doc_ids is not None else list(acc.per_doc.keys())
    seen = set()
    for doc_id in list(ordered_ids) + [d for d in acc.per_doc if d not in (doc_ids or [])]:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        d = acc.per_doc.get(doc_id, DocMetrics())
        lines.append(f"  Document: {doc_id}")
        lines.append(f"      Nodes extracted (entities)   : {d.nodes}")
        lines.append(f"      Edges extracted (triplets)   : {d.edges}")
        lines.append(f"      LLM calls                    : {d.llm_calls}")
        lines.append(f"      LLM input tokens             : {d.input_tokens:,}")
        lines.append(f"      LLM output tokens            : {d.output_tokens:,}")
        lines.append(f"      Embedding calls              : {d.embedding_calls}")
        lines.append(f"      Embedding texts              : {d.embedding_texts:,}")
        lines.append(f"      Embedding tokens (input)     : {d.embedding_tokens:,}")
        lines.append(f"      LLM cost                     : {_money(d.llm_cost_usd)}")
        lines.append(f"      Embedding cost               : {_money(d.embedding_cost_usd)}")
        lines.append(f"      Total cost (LLM + embeddings): {_money(d.total_cost_usd)}")
        lines.append("")

    # ── Global (cross-document denoise/build) phase ───────────────────────────
    g = _global_bucket(acc)
    if any(g.values()):
        lines.append("  GLOBAL DENOISE / BUILD PHASE (shared across all documents)")
        lines.append(sub)
        lines.append(f"      LLM calls                    : {g['llm_calls']}")
        lines.append(f"      LLM input tokens             : {int(g['input_tokens']):,}")
        lines.append(f"      LLM output tokens            : {int(g['output_tokens']):,}")
        lines.append(f"      Embedding calls              : {g['embedding_calls']}")
        lines.append(f"      Embedding texts              : {int(g['embedding_texts']):,}")
        lines.append(f"      Embedding tokens (input)     : {int(g['embedding_tokens']):,}")
        lines.append(f"      LLM cost                     : {_money(g['llm_cost_usd'])}")
        lines.append(f"      Embedding cost               : {_money(g['embedding_cost_usd'])}")
        lines.append(
            f"      Total cost                   : {_money(g['llm_cost_usd'] + g['embedding_cost_usd'])}"
        )
        lines.append("")

    # ── Totals ────────────────────────────────────────────────────────────────
    sum_nodes = sum(d.nodes for d in acc.per_doc.values())
    sum_edges = sum(d.edges for d in acc.per_doc.values())
    lines.append("  TOTALS (entire ingestion - all files)")
    lines.append(sub)
    if final_nodes is not None:
        lines.append(f"      Nodes in final graph         : {final_nodes:,}")
    if final_edges is not None:
        lines.append(f"      Edges in final graph         : {final_edges:,}")
    lines.append(f"      Nodes extracted (sum of docs): {sum_nodes:,}")
    lines.append(f"      Edges extracted (sum of docs): {sum_edges:,}")
    lines.append(f"      Total LLM calls              : {acc.llm_calls:,}")
    lines.append(f"      Total embedding calls        : {acc.embedding_calls:,}")
    lines.append(f"      Total LLM input tokens       : {acc.input_tokens:,}")
    lines.append(f"      Total LLM output tokens      : {acc.output_tokens:,}")
    lines.append(f"      Total embedding tokens       : {acc.embedding_tokens:,}")
    lines.append(f"      Total LLM cost               : {_money(acc.cost_usd)}")
    lines.append(f"      Total embedding cost         : {_money(acc.embedding_cost_usd)}")
    lines.append(f"      TOTAL COST (LLM + embeddings): {_money(acc.total_cost_usd)}")
    lines.append(sep)
    return "\n".join(lines)


def _write_to_file(report_text: str) -> Optional[str]:
    path = get_metrics_file_path()
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(report_text)
            fh.write("\n\n")
        return path
    except Exception as exc:
        logger.warning("Could not write ingestion metrics report to %s: %s", path, exc)
        return None


def write_ingestion_report(
    acc: Optional[LLMMetricsAccumulator],
    *,
    mode: str = "",
    doc_ids: Optional[List[str]] = None,
    final_nodes: Optional[int] = None,
    final_edges: Optional[int] = None,
    elapsed_seconds: Optional[float] = None,
    job_label: str = "",
) -> Dict[str, Any]:
    """Write the metrics report to the configured file and to the logs.

    Returns the structured metrics dict (suitable for the API response). Safe to
    call with ``acc=None`` (no tracking) — it logs a debug note and returns {}.
    """
    if acc is None:
        logger.debug("write_ingestion_report called with no metrics accumulator — skipping")
        return {}

    report_text = build_report_text(
        acc,
        mode=mode,
        doc_ids=doc_ids,
        final_nodes=final_nodes,
        final_edges=final_edges,
        elapsed_seconds=elapsed_seconds,
        job_label=job_label,
    )

    # File (appended, timestamped) — survives in the PVC.
    written_path = _write_to_file(report_text)

    # Logs: full report at DEBUG, concise one-line-per-doc summary at INFO.
    logger.debug("Ingestion metrics report:\n%s", report_text)
    if written_path:
        logger.info("Ingestion metrics report written to %s", written_path)
    for doc_id in (doc_ids if doc_ids is not None else list(acc.per_doc.keys())):
        d = acc.per_doc.get(doc_id, DocMetrics())
        logger.info(
            "  [metrics] doc=%s nodes=%d edges=%d llm_calls=%d (in=%d out=%d) "
            "embed_calls=%d (tok=%d) cost=%s",
            doc_id, d.nodes, d.edges, d.llm_calls, d.input_tokens, d.output_tokens,
            d.embedding_calls, d.embedding_tokens, _money(d.total_cost_usd),
        )
    logger.info(
        "  [metrics] TOTAL docs=%d nodes_final=%s edges_final=%s llm_calls=%d "
        "embed_calls=%d in_tok=%d out_tok=%d embed_tok=%d "
        "llm_cost=%s embed_cost=%s TOTAL=%s",
        len(doc_ids) if doc_ids is not None else len(acc.per_doc),
        final_nodes if final_nodes is not None else "-",
        final_edges if final_edges is not None else "-",
        acc.llm_calls, acc.embedding_calls, acc.input_tokens, acc.output_tokens,
        acc.embedding_tokens, _money(acc.cost_usd), _money(acc.embedding_cost_usd),
        _money(acc.total_cost_usd),
    )

    return metrics_to_dict(
        acc, mode=mode, doc_ids=doc_ids, final_nodes=final_nodes, final_edges=final_edges,
    )
