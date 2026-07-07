"""
graph.ingest_graph — ADT LangGraph Ingestion Pipeline
=======================================================
Wraps the ingestion pipeline stages using ADT's ``Graph`` class,
which provides metadata and MemorySaver checkpoint support on top
of LangGraph's ``StateGraph``.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict

from langgraph.graph import END

from models.state import IngestState

logger = logging.getLogger("adt_KAG")


async def _extract_and_build_kg(state: IngestState) -> Dict[str, Any]:
    """Node: chunk documents, extract triplets, denoise, build KG."""
    from ingestion.pipeline import run_ingestion_pipeline

    documents = state.get("documents", [])
    if not documents:
        return {"errors": ["No documents provided"], "extraction_complete": False}

    docs = []
    doc_ids = []
    for doc_text in documents:
        doc_id = hashlib.md5(doc_text[:200].encode()).hexdigest()[:12]
        docs.append({"id": doc_id, "content": doc_text})
        doc_ids.append(doc_id)

    t0 = time.time()
    kg = await run_ingestion_pipeline(
        documents=docs,
        max_token_size=1200,
        overlap_token_size=100,
        embedding_batch_size=256,
        similarity_threshold=0.95,
        enable_denoising=True,
    )
    elapsed = time.time() - t0

    return {
        "doc_ids": doc_ids,
        "extraction_complete": True,
        "denoised": True,
        "kg_stats": {
            "num_passages": len(kg.passages),
            "num_entities": len(kg.entities),
            "num_triplets": len(kg.triplets),
            "time_seconds": round(elapsed, 2),
        },
        "_kg": kg,
    }


async def _push_to_stores(state: IngestState) -> Dict[str, Any]:
    """Node: push KG to Neo4j + pgvector + Redis."""
    from ingestion.kg_construction import push_kg_to_persistent_stores

    kg = state.get("_kg")
    if kg is None:
        return {"errors": ["No KG to push"]}

    pipeline = state.get("_pipeline")
    if pipeline is None:
        return {"errors": ["No pipeline reference"]}

    t0 = time.time()
    await push_kg_to_persistent_stores(
        kg=kg,
        neo4j_store=pipeline.neo4j,
        triplet_vdb=pipeline.triplet_vdb,
        passage_vdb=pipeline.passage_vdb,
        redis_store=pipeline.redis_store,
    )
    push_time = time.time() - t0

    try:
        neo4j_stats = await pipeline.neo4j.graph_stats()
    except Exception:
        neo4j_stats = {"nodes": 0, "edges": 0}

    return {
        "neo4j_stats": neo4j_stats,
        "kg_stats": {
            **state.get("kg_stats", {}),
            "push_seconds": round(push_time, 2),
        },
    }


def build_ingest_graph() -> "CompiledGraph":
    """
    Build and compile the ingestion pipeline using ADT's Graph class.

    Pipeline: extract_and_build_kg → push_to_stores → END

    Uses ``adt_core.graphs.Graph`` which wraps LangGraph's ``StateGraph``
    with metadata and ``MemorySaver`` checkpoint support.
    """
    from adt_core.graphs.graph import Graph

    metadata = {
        "name": "adt_kag_ingestion",
        "description": "adt_KAG ingestion pipeline: chunking + extraction + denoising + persist",
        "version": "1.0",
    }

    graph = Graph(IngestState, metadata)

    graph.add_node("extract_and_build_kg", _extract_and_build_kg)
    graph.add_node("push_to_stores", _push_to_stores)

    graph.set_entry_point("extract_and_build_kg")
    graph.add_edge("extract_and_build_kg", "push_to_stores")
    graph.add_edge("push_to_stores", END)

    return graph.compile()
