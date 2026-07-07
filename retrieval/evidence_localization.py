"""
retrieval.evidence_localization  –  Phase III: Logical Path-Guided Evidence Localization
========================================================================================
1. Path-Guided Scoring: Score passages using HyperNode paths + Triple-to-Passage Index
2. Dense Passage Retrieval (DPR): Complement with semantic similarity
3. Hybrid Retrieval: Merge both signals for final context

Key Formula (Eq. 4):
    Score(p) = Σ_{H ∈ H_final} Σ_{τ ∈ H} I(p ∈ Φ(τ)) · e^{-dist(H,q)} · w_{p,τ}
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from models.schemas import KnowledgeGraph
from .hypernode import HyperNode
from core.llm_bridge import embed_query_text_async, embed_texts_async

logger = logging.getLogger("adt_KAG")


@dataclass
class ScoredPassage:
    passage_id: str
    content: str
    score: float
    source: str  # "logical" or "dense"


def path_guided_scoring(
    H_final: List[HyperNode],
    kg: KnowledgeGraph,
    local_triplets: Optional[List] = None,
    redis_store=None,
) -> Dict[str, float]:
    """
    Score(p) = Σ_{H ∈ H_final} Σ_{τ ∈ H} I(p ∈ Φ(τ)) · e^{-dist(H,q)} · w_{p,τ}

    If local_triplets is provided, uses those for index lookups instead of kg.triplets.
    This avoids requiring the full KG triplet list in memory.
    """
    passage_scores: Dict[str, float] = defaultdict(float)
    triplet_list = local_triplets if local_triplets is not None else kg.triplets
    phi_entries_by_relation: Dict[str, List] = {}

    if redis_store is not None and not kg.triple_to_passage_index:
        relation_ids = []
        seen_relation_ids: Set[str] = set()
        for hypernode in H_final:
            for triplet_idx in hypernode.triplet_indices:
                if triplet_idx >= len(triplet_list):
                    continue
                relation_id = triplet_list[triplet_idx].relation_id
                if relation_id not in seen_relation_ids:
                    seen_relation_ids.add(relation_id)
                    relation_ids.append(relation_id)
        phi_entries_by_relation = redis_store.get_phi_entries_bulk(relation_ids)

    for hypernode in H_final:
        # distance_to_query is now cosine similarity (higher = more relevant)
        kappa = max(hypernode.distance_to_query, 0.0)

        for triplet_idx in hypernode.triplet_indices:
            if triplet_idx >= len(triplet_list):
                continue
            triplet = triplet_list[triplet_idx]
            # Look up by relation_id (primary) or triplet key (backward compat)
            phi_key = triplet.relation_id
            if kg.triple_to_passage_index:
                if phi_key not in kg.triple_to_passage_index:
                    phi_key = triplet.key
                phi_entries = kg.triple_to_passage_index.get(phi_key, [])
            else:
                phi_entries = phi_entries_by_relation.get(phi_key, [])
            if not phi_entries and phi_key not in kg.triple_to_passage_index:
                phi_key = triplet.key
            if not phi_entries and redis_store is not None:
                phi_entries = redis_store.get_phi_entry(phi_key)
            for entry in phi_entries:
                passage_id = entry.passage_id if hasattr(entry, "passage_id") else entry.get("passage_id")
                weight = entry.weight if hasattr(entry, "weight") else entry.get("weight", 0.0)
                if passage_id:
                    passage_scores[passage_id] += kappa * float(weight)

    return dict(passage_scores)


async def dense_passage_retrieval(
    query: str,
    kg: KnowledgeGraph,
    top_k: int = 10,
    query_embedding: Optional[np.ndarray] = None,
    passage_vdb=None,
) -> List[Tuple[str, float]]:
    # Prefer pgvector similarity search (avoids loading all embeddings in memory)
    if passage_vdb is not None:
        v_q = query_embedding
        if v_q is None:
            v_q = await embed_query_text_async(query)
            v_q = v_q / (np.linalg.norm(v_q) + 1e-10)
        results = await passage_vdb.query_similar(v_q, top_k=top_k)
        return [(r["id"], float(r.get("similarity", 0.0))) for r in results]

    # Fallback: in-memory if passage_vdb not provided
    if kg.passage_embeddings is None or len(kg.passage_ids) == 0:
        return []

    if query_embedding is not None:
        v_q = query_embedding
    else:
        v_q = await embed_query_text_async(query)
        v_q = v_q / (np.linalg.norm(v_q) + 1e-10)

    similarities = kg.passage_embeddings @ v_q

    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append((kg.passage_ids[idx], float(similarities[idx])))

    return results


def lexical_passage_retrieval(
    query: str,
    top_k: int = 30,
    opensearch_store=None,
    doc_id: Optional[str] = None,
    boost_terms: Optional[List[str]] = None,
) -> List[Tuple[str, float]]:
    """Sparse/BM25 passage retrieval via OpenSearch. Returns ``[(passage_id,
    score)]``; empty list when the lexical arm is unavailable (safe fallback)."""
    if opensearch_store is None:
        return []
    try:
        return opensearch_store.search(
            query, top_k=top_k, doc_id=doc_id, boost_terms=boost_terms,
        )
    except Exception as exc:  # never let the lexical arm break retrieval
        logger.warning("lexical_passage_retrieval failed (returning empty): %s", exc)
        return []


def _rrf_merge(*ranked_lists: List[Tuple[str, float]], k: int = 60) -> List[Tuple[str, float]]:
    """Reciprocal Rank Fusion of any number of ranked ``[(id, score)]`` lists.

    RRF is scale-free (no score normalization needed) and robust when arms have
    incomparable score ranges — ideal for fusing cosine similarity with BM25.
    """
    fused: Dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (pid, _score) in enumerate(ranked):
            if pid:
                fused[pid] += 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


async def hybrid_evidence_localization(
    query: str,
    H_final: List[HyperNode],
    kg: KnowledgeGraph,
    M: int = 4,
    L: int = 10,
    query_embedding: Optional[np.ndarray] = None,
    precomputed_dense: Optional[List[Tuple[str, float]]] = None,
    local_triplets: Optional[List] = None,
    passage_vdb=None,
    redis_store=None,
    opensearch_store=None,
    doc_filter: Optional[str] = None,
    boost_terms: Optional[List[str]] = None,
    lexical_pool: int = 30,
    dense_pool: int = 30,
    rrf_k: int = 60,
) -> List[ScoredPassage]:
    """
    Hybrid retrieval: up to M logical path-guided passages + L dense/naive passages.

    Optional params to avoid redundant work:
      query_embedding   — pre-computed query vector (skips re-embed)
      precomputed_dense — pre-computed dense retrieval results (skips DPR entirely)
      local_triplets    — local subgraph triplets (avoids needing full KG triplet list)
      passage_vdb       — pgvector store for DPR (avoids in-memory passage embeddings)
      redis_store       — Redis store for passage content lookup
    """
    logger.info(f"Phase III: Evidence Localization (logical_quota={M}, naive_chunks={L})")

    final_passages: List[ScoredPassage] = []
    seen_ids: Set[str] = set()

    if H_final:
        logger.info("Phase III: Computing path-guided scores...")
        passage_scores = path_guided_scoring(
            H_final,
            kg,
            local_triplets=local_triplets,
            redis_store=redis_store,
        )

        sorted_passages = sorted(passage_scores.items(), key=lambda x: x[1], reverse=True)

        for passage_id, score in sorted_passages:
            if len(final_passages) >= M:
                break
            if passage_id in seen_ids:
                continue
            # Resolve passage content from kg.passages or redis_store
            content = None
            if passage_id in kg.passages:
                content = kg.passages[passage_id].content
            elif redis_store is not None:
                pdata = redis_store.get_passage(passage_id)
                if pdata:
                    content = pdata.get("content", "")
            if not content:
                continue

            seen_ids.add(passage_id)
            final_passages.append(ScoredPassage(
                passage_id=passage_id,
                content=content,
                score=score,
                source="logical",
            ))

        logger.info(f"  Logical path-guided: {len(final_passages)} passages")

    dense_target = max(0, L)
    if dense_target > 0:
        logger.info(
            f"Phase III: Dense+Lexical retrieval for {dense_target} naive chunks "
            f"(lexical={'on' if opensearch_store is not None else 'off'})..."
        )
        if precomputed_dense is not None:
            dense_results = precomputed_dense
        else:
            dense_results = await dense_passage_retrieval(
                query=query,
                kg=kg,
                top_k=max(dense_pool, dense_target + len(seen_ids)),
                query_embedding=query_embedding,
                passage_vdb=passage_vdb,
            )

        # Sparse/BM25 arm — exact-term matching for identifier/keyword queries.
        lexical_results = lexical_passage_retrieval(
            query=query,
            top_k=lexical_pool,
            opensearch_store=opensearch_store,
            doc_id=doc_filter,
            boost_terms=boost_terms,
        )

        # Reciprocal Rank Fusion of the two arms (dense degrades gracefully to
        # dense-only ordering when lexical is unavailable).
        if lexical_results:
            fused = _rrf_merge(dense_results, lexical_results, k=rrf_k)
            logger.info(
                "  Fused dense(%d) + lexical(%d) → %d candidates via RRF",
                len(dense_results), len(lexical_results), len(fused),
            )
        else:
            fused = dense_results

        dense_added = 0
        for passage_id, sim_score in fused:
            if dense_added >= dense_target:
                break
            if passage_id in seen_ids:
                continue
            # Resolve passage content from kg.passages, redis_store, or DPR content
            content = None
            if passage_id in kg.passages:
                content = kg.passages[passage_id].content
            elif redis_store is not None:
                pdata = redis_store.get_passage(passage_id)
                if pdata:
                    content = pdata.get("content", "")
            if not content:
                continue

            seen_ids.add(passage_id)
            dense_added += 1
            final_passages.append(ScoredPassage(
                passage_id=passage_id,
                content=content,
                score=sim_score,
                source="dense",
            ))

        logger.info(f"  Dense retrieval: {dense_added} passages added")

    logger.info(f"Phase III: Final context = {len(final_passages)} passages "
                f"({sum(1 for p in final_passages if p.source == 'logical')} logical + "
                f"{sum(1 for p in final_passages if p.source == 'dense')} dense)")

    return final_passages
