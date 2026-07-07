"""
graph.query_graph — ADT LangGraph Query Pipeline
==================================================
Wraps the query pipeline (Phase II + Phase III + LLM) using ADT's
``Graph`` class for metadata and checkpoint support.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict

from langgraph.graph import END

from models.state import QueryState

logger = logging.getLogger("adt_KAG")


async def _hypernode_expansion(state: QueryState) -> Dict[str, Any]:
    """Node: Phase II — Iterative HyperNode Expansion."""
    from retrieval.hypernode import iterative_hypernode_expansion

    pipeline = state.get("_pipeline")
    if pipeline is None or not pipeline.is_ready:
        return {"errors": ["Pipeline not ready"], "answer": "No data ingested yet."}

    query = state["query"]
    N = state.get("n_hops", pipeline.config.N)
    n = state.get("n", pipeline.config.n)
    k = state.get("k", pipeline.config.k)

    t0 = time.time()
    H_final, iteration_history, v_q, local_triplets = await iterative_hypernode_expansion(
        query=query,
        kg=pipeline.kg,
        N=N, n=n, k=k,
        embedding_batch_size=pipeline.config.embedding_batch_size,
        neo4j_store=pipeline.neo4j,
        triplet_vdb=pipeline.triplet_vdb,
    )
    phase2_time = time.time() - t0

    # Collect graph data for trace
    seed_entities, path_entities, path_edges = set(), set(), set()
    if H_final:
        for hn in H_final[:n]:
            for t in hn.get_triplets(local_triplets):
                if t.head_id:
                    seed_entities.add(t.head_id)
                if t.tail_id:
                    seed_entities.add(t.tail_id)
        for hn in H_final:
            for t in hn.get_triplets(local_triplets):
                if t.head_id:
                    path_entities.add(t.head_id)
                if t.tail_id:
                    path_entities.add(t.tail_id)
                if t.head_id and t.tail_id:
                    path_edges.add((t.head_id, t.tail_id))

    return {
        "_H_final": H_final,
        "_local_triplets": local_triplets,
        "_query_embedding": v_q,
        "trace": {
            **state.get("trace", {}),
            "phase2": {
                "time_seconds": round(phase2_time, 3),
                "num_final_hypernodes": len(H_final),
                "seed_entities": list(seed_entities),
                "path_entities": list(path_entities),
                "path_edges": list(path_edges),
                "iteration_history": iteration_history,
            },
        },
    }


async def _evidence_localization(state: QueryState) -> Dict[str, Any]:
    """Node: Phase III — Evidence Localization."""
    from retrieval.evidence_localization import hybrid_evidence_localization

    pipeline = state.get("_pipeline")
    H_final = state.get("_H_final", [])
    local_triplets = state.get("_local_triplets")
    query_embedding = state.get("_query_embedding")
    query = state["query"]
    mode = state.get("mode", "hybrid")
    M = state.get("M", pipeline.config.M)
    L = state.get("L", pipeline.config.L)

    t0 = time.time()
    if mode == "graph_only":
        context_passages = []
    else:
        context_passages = await hybrid_evidence_localization(
            query=query,
            H_final=H_final,
            kg=pipeline.kg,
            M=M,
            L=L,
            query_embedding=query_embedding,
            local_triplets=local_triplets,
            passage_vdb=pipeline.passage_vdb,
            redis_store=pipeline.redis_store,
        )
    phase3_time = time.time() - t0

    trace = state.get("trace", {})
    trace["phase3"] = {
        "time_seconds": round(phase3_time, 3),
        "retrieval_mode": mode,
        "passages": [
            {
                "passage_id": p.passage_id,
                "score": round(p.score, 4),
                "source": p.source,
                "content_preview": p.content[:200] + "..." if len(p.content) > 200 else p.content,
            }
            for p in context_passages
        ],
    }

    return {
        "_context_passages": context_passages,
        "trace": trace,
    }


async def _generate_answer(state: QueryState) -> Dict[str, Any]:
    """Node: LLM answer generation."""
    from core.llm_bridge import llm_complete
    from core.prompts import QA_RESPONSE_PROMPT

    pipeline = state.get("_pipeline")
    H_final = state.get("_H_final", [])
    local_triplets = state.get("_local_triplets") or []
    context_passages = state.get("_context_passages", [])
    question = state["query"]

    # Build context from H_final + passages
    hfinal_lines = []
    if H_final and local_triplets:
        hfinal_lines.append("[Structured Knowledge from HyperNode Expansion (H_final)]")
        seen = set()
        for hn in H_final:
            for t in hn.get_triplets(local_triplets):
                s = f"{t.head} -> {t.relation} -> {t.tail}"
                if s not in seen:
                    seen.add(s)
                    hfinal_lines.append(f"  • {s}")

    passage_text = "\n\n".join(
        f"[Passage {i+1} ({p.source})] {p.content}"
        for i, p in enumerate(context_passages)
    )

    parts = []
    if hfinal_lines:
        parts.append("\n".join(hfinal_lines))
    if passage_text.strip():
        parts.append(passage_text)
    context_text = "\n\n".join(parts)

    t0 = time.time()
    if not context_text.strip():
        answer = "I don't have enough information to answer this question based on the ingested documents."
    else:
        prompt = QA_RESPONSE_PROMPT.format(context=context_text, question=question)
        answer = await llm_complete(
            prompt=prompt,
            system_prompt="You are a precise QA assistant. Answer based only on the provided context.",
        )
    gen_time = time.time() - t0

    trace = state.get("trace", {})
    trace["generation"] = {
        "time_seconds": round(gen_time, 3),
        "context_length": len(context_text),
    }

    return {"answer": answer, "trace": trace}


def build_query_graph() -> "CompiledGraph":
    """
    Build and compile the query pipeline using ADT's Graph class.

    Pipeline: hypernode_expansion → evidence_localization → generate_answer → END

    Uses ``adt_core.graphs.Graph`` which wraps LangGraph's ``StateGraph``
    with metadata and ``MemorySaver`` checkpoint support.
    """
    from adt_core.graphs.graph import Graph

    metadata = {
        "name": "adt_kag_query",
        "description": "adt_KAG query pipeline: HyperNode expansion + evidence localization + answer generation",
        "version": "1.0",
    }

    graph = Graph(QueryState, metadata)

    graph.add_node("hypernode_expansion", _hypernode_expansion)
    graph.add_node("evidence_localization", _evidence_localization)
    graph.add_node("generate_answer", _generate_answer)

    graph.set_entry_point("hypernode_expansion")
    graph.add_edge("hypernode_expansion", "evidence_localization")
    graph.add_edge("evidence_localization", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()
