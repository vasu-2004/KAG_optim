"""
retrieval.hypernode  –  Phase II: Iterative HyperNode Expansion
================================================================
Implements the core HyperNode mechanism from the HELP paper:
  1. HyperNode Serialization (Section 3.2.1)
  2. Iterative Expansion Process (Section 3.2.2)
  3. Pruning via Semantic Distance (beam search)

Algorithm 1 from the paper is implemented here.

N-hop Subgraph Optimisation
----------------------------
Instead of loading ALL triplets into memory, Phase II now:
  1. Finds seed triplets via pgvector similarity search
  2. Identifies seed entities from those triplets
  3. Fetches only the N-hop subgraph from Neo4j around seed entities
  4. Builds a local mini-KG for expansion
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np

from models.schemas import KnowledgeGraph, Triplet
from core.llm_bridge import embed_query_text_async, embed_texts_async

logger = logging.getLogger("adt_KAG")

# Subgraph LRU cache — avoid repeated Neo4j fetches for same seed entities
_SUBGRAPH_CACHE_SIZE = 32
_subgraph_cache: OrderedDict[frozenset, '_LocalSubgraph'] = OrderedDict()


# ═══════════════════════════════════════════════════════════════════════════════
#  HyperNode Data Structure
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class HyperNode:
    """
    A HyperNode H = {τ_1, ..., τ_m} is a cumulative unit instantiated by
    merging m coherent knowledge triplets into a unified semantic representation.
    """
    triplet_indices: FrozenSet[int]
    embedding: Optional[np.ndarray] = None
    distance_to_query: float = -1.0  # cosine similarity (higher = more relevant)

    def __hash__(self):
        return hash(self.triplet_indices)

    def __eq__(self, other):
        return isinstance(other, HyperNode) and self.triplet_indices == other.triplet_indices

    def get_triplets(self, triplet_list: list) -> List[Triplet]:
        n = len(triplet_list)
        return [triplet_list[i] for i in sorted(self.triplet_indices) if i < n]

    def get_entities(self, triplet_list: list) -> Set[str]:
        """Return entity IDs (node_ids) from this HyperNode's triplets."""
        entities = set()
        for triplet in self.get_triplets(triplet_list):
            if triplet.head_id:
                entities.add(triplet.head_id)
            if triplet.tail_id:
                entities.add(triplet.tail_id)
        return entities


# ═══════════════════════════════════════════════════════════════════════════════
#  HyperNode Serialization (Section 3.2.1)
# ═══════════════════════════════════════════════════════════════════════════════

def serialize_hypernode(hypernode: HyperNode, triplet_list: list) -> str:
    """
    Deterministic linearization S(·) — maps a HyperNode into text for embedding.
    S(H) = join[τ ∈ sorted(H)] concat(h_τ, r_τ, t_τ)
    """
    triplets = hypernode.get_triplets(triplet_list)
    sorted_triplets = sorted(triplets, key=lambda t: (t.head.lower(), t.relation.lower(), t.tail.lower()))
    parts = [f"{t.head} {t.relation} {t.tail}" for t in sorted_triplets]
    return "; ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
#  Local Subgraph (used for N-hop expansion)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class _LocalSubgraph:
    triplets: List[Triplet]
    triplet_embeddings: Optional[np.ndarray]
    adjacency: Dict[str, Set[int]]
    source: str
    # Maps local index → original relation_id (from Neo4j key)
    local_idx_to_relation_id: Dict[int, str] = field(default_factory=dict)


def _normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    return embeddings / norms


async def _embed_texts_batched(texts: List[str], batch_size: int) -> np.ndarray:
    batches = [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
    if not batches:
        return np.empty((0, 0), dtype="float32")
    if len(batches) == 1:
        return await embed_texts_async(batches[0])
    results = await asyncio.gather(*[embed_texts_async(batch) for batch in batches])
    return np.concatenate(results, axis=0)


async def _ensure_local_triplet_embeddings(
    subgraph: _LocalSubgraph,
    embedding_batch_size: int,
    triplet_vdb=None,
) -> Optional[np.ndarray]:
    if subgraph.triplet_embeddings is not None:
        return subgraph.triplet_embeddings
    if not subgraph.triplets:
        return None

    texts = [triplet.serialize() for triplet in subgraph.triplets]
    if triplet_vdb is not None and hasattr(triplet_vdb, "get_embeddings_by_contents"):
        try:
            stored_embeddings = await triplet_vdb.get_embeddings_by_contents(texts)
            if len(stored_embeddings) == len(set(texts)):
                ordered_embeddings = [stored_embeddings[text] for text in texts]
                subgraph.triplet_embeddings = _normalize_embeddings(
                    np.vstack(ordered_embeddings).astype("float32")
                )
                logger.info(
                    "[Subgraph] Loaded %d local triplet embeddings from pgvector",
                    len(texts),
                )
                return subgraph.triplet_embeddings
        except Exception as exc:
            logger.warning(
                "[Subgraph] Failed to load local embeddings from pgvector, falling back to direct embedding: %s",
                exc,
            )

    subgraph.triplet_embeddings = _normalize_embeddings(
        await _embed_texts_batched(texts, embedding_batch_size)
    )
    return subgraph.triplet_embeddings


async def _build_local_subgraph(
    seed_entity_ids: List[str],
    n_hops: int,
    neo4j_store,
    embedding_batch_size: int = 256,
) -> _LocalSubgraph:
    """Build a local subgraph from Neo4j around seed entities.

    Parameters
    ----------
    seed_entity_ids : list of node_id strings (ent-xxx)
    """
    subgraph_entity_ids: Set[str] = set()
    subgraph_rows: List[dict] = []
    subgraph_entity_ids, subgraph_rows = await neo4j_store.get_n_hop_subgraph(
        seed_entity_ids=seed_entity_ids,
        n_hops=n_hops,
    )

    triplets: List[Triplet] = []
    seen_keys: Set[str] = set()
    local_idx_to_relation_id: Dict[str, str] = {}
    for row in subgraph_rows:
        key = row.get("key", "")
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        idx = len(triplets)
        triplets.append(Triplet(
            head=row.get("head", ""),
            relation=row.get("relation", ""),
            tail=row.get("tail", ""),
            description=row.get("description", ""),
            head_id=row.get("head_id", ""),
            tail_id=row.get("tail_id", ""),
        ))
        local_idx_to_relation_id[idx] = key

    # Build adjacency using entity node_ids (not names) to avoid collisions
    adjacency: Dict[str, Set[int]] = defaultdict(set)
    for idx, t in enumerate(triplets):
        if t.head_id:
            adjacency[t.head_id].add(idx)
        if t.tail_id:
            adjacency[t.tail_id].add(idx)

    logger.info(
        f"[Subgraph] Built local subgraph: {len(triplets)} triplets, "
        f"{len(adjacency)} adj entries from {len(seed_entity_ids)} seeds; embeddings deferred"
    )
    return _LocalSubgraph(
        triplets=triplets,
        triplet_embeddings=None,
        adjacency=adjacency,
        source="neo4j",
        local_idx_to_relation_id=local_idx_to_relation_id,
    )


def _build_seed_hypernodes(
    seed_triplets: List[Triplet],
    seed_results: List[dict],
    local_key_to_idx: Dict[str, int],
    limit: int,
) -> List[HyperNode]:
    """Reuse pgvector seed similarities for 1-triplet HyperNodes instead of re-embedding them."""
    similarity_by_key: Dict[str, float] = {}
    for row in seed_results:
        head = row.get("head", "")
        relation = row.get("relation", "")
        tail = row.get("tail", "")
        if not head or not relation or not tail:
            continue
        key = f"{head.lower().strip()}||{relation.lower().strip()}||{tail.lower().strip()}"
        if key not in similarity_by_key:
            similarity_by_key[key] = float(row.get("similarity", 0.0))

    hypernodes: List[HyperNode] = []
    seen_indices: Set[int] = set()
    for triplet in seed_triplets:
        idx = local_key_to_idx.get(triplet.key)
        if idx is None or idx in seen_indices:
            continue
        seen_indices.add(idx)
        hypernodes.append(
            HyperNode(
                triplet_indices=frozenset([int(idx)]),
                distance_to_query=similarity_by_key.get(triplet.key, 0.0),
            )
        )
        if len(hypernodes) >= limit:
            break
    return hypernodes


# ═══════════════════════════════════════════════════════════════════════════════
#  Algorithm 1: Iterative HyperNode Expansion
# ═══════════════════════════════════════════════════════════════════════════════

async def iterative_hypernode_expansion(
    query: str,
    kg: KnowledgeGraph,
    N: int = 2,
    n: int = 3,
    k: int = 50,
    embedding_batch_size: int = 256,
    neo4j_store=None,
    triplet_vdb=None,
    query_embedding: Optional[np.ndarray] = None,
) -> Tuple[List[HyperNode], List[dict], np.ndarray, List[Triplet]]:
    """
    Algorithm 1: Iterative HyperNode Expansion.
    Fixed 2 hops with 3-hop subgraph. HyperNodes are scored by averaging the
    precomputed triplet embeddings of their members (compositional scoring).

    Returns:
        (H_final, iteration_history, query_embedding, local_triplets)
    """
    if neo4j_store is None or triplet_vdb is None:
        raise ValueError(
            "neo4j_store and triplet_vdb are required for HyperNode expansion. "
            "Ensure Neo4j and PostgreSQL are available."
        )

    # Force N=2 (fixed 2 hops)
    N = min(N, 2)

    return await _expansion_via_subgraph(
        query, kg, N, n, k, embedding_batch_size,
        neo4j_store, triplet_vdb, query_embedding=query_embedding,
    )


async def _expansion_via_subgraph(
    query: str,
    kg: KnowledgeGraph,
    N: int,
    n: int,
    k: int,
    embedding_batch_size: int,
    neo4j_store,
    triplet_vdb,
    query_embedding: Optional[np.ndarray] = None,
) -> Tuple[List[HyperNode], List[dict], np.ndarray, List[Triplet]]:
    iteration_history: List[dict] = []

    logger.info(f"Phase II (subgraph): Encoding query (N={N}, n={n}, k={k})")
    if query_embedding is not None:
        v_q = query_embedding
        v_q = v_q / (np.linalg.norm(v_q) + 1e-10)
    else:
        query_embedding = await embed_query_text_async(query)
        v_q = query_embedding
        v_q = v_q / (np.linalg.norm(v_q) + 1e-10)

    seed_results = await triplet_vdb.query_similar(v_q, top_k=n)
    if not seed_results:
        logger.warning("No seed triplets found via pgvector")
        return [], iteration_history, v_q, []

    seed_triplets: List[Triplet] = []
    seed_entities: Set[str] = set()
    for r in seed_results:
        head = r.get("head", "")
        relation = r.get("relation", "")
        tail = r.get("tail", "")
        head_id = r.get("head_id", "")
        tail_id = r.get("tail_id", "")
        if head and relation and tail:
            seed_triplets.append(Triplet(
                head=head, relation=relation, tail=tail,
                head_id=head_id, tail_id=tail_id,
            ))
            if head_id:
                seed_entities.add(head_id)
            if tail_id:
                seed_entities.add(tail_id)

    if not seed_triplets:
        logger.warning("Could not reconstruct seed triplets from pgvector results")
        return [], iteration_history, v_q, []

    if not seed_entities:
        logger.warning("Seed triplets have no entity IDs — cannot build subgraph")
        return [], iteration_history, v_q, []

    logger.info(f"Phase II: Found {len(seed_triplets)} seed triplets, "
                f"{len(seed_entities)} seed entities")

    # Check subgraph cache first
    cache_key = frozenset(seed_entities)
    subgraph = _subgraph_cache.get(cache_key)
    if subgraph is not None:
        _subgraph_cache.move_to_end(cache_key)
        logger.info(f"Phase II: Subgraph cache HIT ({len(subgraph.triplets)} triplets)")
    else:
        subgraph = await _build_local_subgraph(
            seed_entity_ids=list(seed_entities),
            n_hops=2,  # 2-hop subgraph matches our 2-hop expansion
            neo4j_store=neo4j_store,
            embedding_batch_size=embedding_batch_size,
        )
        # Cache the subgraph
        _subgraph_cache[cache_key] = subgraph
        _subgraph_cache.move_to_end(cache_key)
        while len(_subgraph_cache) > _SUBGRAPH_CACHE_SIZE:
            _subgraph_cache.popitem(last=False)

    if not subgraph.triplets:
        logger.warning("Empty subgraph — falling back to seed triplets only")
        return [], iteration_history, v_q, []

    local_triplets = subgraph.triplets
    local_adjacency = subgraph.adjacency

    # Load per-triplet embeddings from triplet_vdb up front. HyperNode candidates
    # are scored by AVERAGING their constituent triplet embeddings (compositional
    # scoring) instead of re-embedding the serialized HyperNode from scratch.
    local_embeddings = await _ensure_local_triplet_embeddings(
        subgraph,
        embedding_batch_size,
        triplet_vdb=triplet_vdb,
    )
    if local_embeddings is None:
        logger.warning("Subgraph embedding load failed — no local triplet embeddings available")
        return [], iteration_history, v_q, local_triplets

    local_key_to_idx = {t.key: i for i, t in enumerate(local_triplets)}
    seed_indices = []
    for st in seed_triplets:
        if st.key in local_key_to_idx:
            seed_indices.append(local_key_to_idx[st.key])

    H_current = _build_seed_hypernodes(seed_triplets, seed_results, local_key_to_idx, n)

    if not seed_indices:
        sims = local_embeddings @ v_q
        seed_indices = np.argsort(sims)[::-1][:n].tolist()
        H_current = []

    logger.info(f"Phase II: {len(seed_indices)} seed indices in local subgraph "
                f"(total subgraph: {len(local_triplets)} triplets)")

    if not H_current:
        for idx in seed_indices[:n]:
            hn = HyperNode(triplet_indices=frozenset([int(idx)]))
            H_current.append(hn)
        _score_hypernodes_compositional(H_current, local_embeddings, v_q)

    iteration_history.append({
        "step": "seed",
        "label": "H_1 (Seed HyperNodes)",
        "count": len(H_current),
        "hypernodes": [
            {
                "triplets": [t.serialize() for t in hn.get_triplets(local_triplets)],
                "distance_to_query": round(hn.distance_to_query, 4),
            }
            for hn in H_current
        ],
    })

    for hop in range(2, N + 1):
        logger.info(f"Phase II: Expansion hop {hop}/{N} — {len(H_current)} active HyperNodes")
        t_hop = time.time()

        C_cand: List[HyperNode] = []
        seen_candidates: Set[FrozenSet[int]] = set()

        for hn in H_current:
            entities = hn.get_entities(local_triplets)
            adjacent_indices: Set[int] = set()
            for entity in entities:
                if entity in local_adjacency:
                    adjacent_indices.update(local_adjacency[entity])
            adjacent_indices -= hn.triplet_indices

            for tau_next in adjacent_indices:
                new_indices = hn.triplet_indices | frozenset([tau_next])
                if new_indices not in seen_candidates:
                    seen_candidates.add(new_indices)
                    C_cand.append(HyperNode(triplet_indices=new_indices))

        if not C_cand:
            logger.info(f"  No candidates at hop {hop} — stopping expansion")
            break

        logger.info(f"  Generated {len(C_cand)} candidate HyperNodes")

        total_candidates = len(C_cand)

        # Score candidates compositionally: average the precomputed triplet
        # embeddings of each HyperNode (loaded from triplet_vdb) instead of
        # re-embedding the whole serialized HyperNode from scratch.
        _score_hypernodes_compositional(C_cand, local_embeddings, v_q)
        C_cand.sort(key=lambda h: h.distance_to_query, reverse=True)
        H_current = C_cand[:k]

        logger.info(f"  After pruning: {len(H_current)} HyperNodes "
                     f"(best sim={H_current[0].distance_to_query:.4f}, hop_time={time.time()-t_hop:.3f}s)")

        iteration_history.append({
            "step": f"hop_{hop}",
            "label": f"H_{hop} (After Expansion Hop {hop})",
            "candidates_before_pruning": total_candidates,
            "count": len(H_current),
            "best_distance": round(H_current[0].distance_to_query, 4),
            "hypernodes": [
                {
                    "triplets": [t.serialize() for t in hn.get_triplets(local_triplets)],
                    "distance_to_query": round(hn.distance_to_query, 4),
                }
                for hn in H_current
            ],
        })

    logger.info(f"Phase II (subgraph): Expansion complete — {len(H_current)} final HyperNodes")

    # Remap to full KG indices for Phase III
    if kg is not None and kg.relation_id_to_index:
        remapped = []
        for hn in H_current:
            new_indices = set()
            for local_idx in hn.triplet_indices:
                # Use stored relation_id from Neo4j (not computed property)
                rel_id = subgraph.local_idx_to_relation_id.get(local_idx)
                if rel_id and rel_id in kg.relation_id_to_index:
                    new_indices.add(kg.relation_id_to_index[rel_id])
            # Always replace — never keep stale local indices
            object.__setattr__(hn, "triplet_indices", frozenset(new_indices))
            if new_indices:
                remapped.append(hn)
        if remapped:
            H_current = remapped
        else:
            logger.warning("Phase II: No HyperNodes could be remapped to KG indices")

    return H_current, iteration_history, v_q, local_triplets


async def _embed_and_score_hypernodes(
    hypernodes: List[HyperNode],
    triplet_list: list,
    v_q: np.ndarray,
    batch_size: int = 256,
) -> List[HyperNode]:
    """Serialize, embed, and compute distance-to-query for HyperNodes."""
    if not hypernodes:
        return hypernodes

    text_to_positions: Dict[str, List[int]] = defaultdict(list)
    unique_texts: List[str] = []
    for index, hypernode in enumerate(hypernodes):
        text = serialize_hypernode(hypernode, triplet_list)
        if text not in text_to_positions:
            unique_texts.append(text)
        text_to_positions[text].append(index)

    unique_embeddings = await _embed_texts_batched(unique_texts, batch_size)
    embeddings_matrix = np.empty((len(hypernodes), unique_embeddings.shape[1]), dtype="float32")
    for unique_idx, text in enumerate(unique_texts):
        for position in text_to_positions[text]:
            embeddings_matrix[position] = unique_embeddings[unique_idx]

    embeddings_matrix = _normalize_embeddings(embeddings_matrix)
    # Cosine similarity (dot product of L2-normalised vectors)
    similarities = embeddings_matrix @ v_q

    for idx, hn in enumerate(hypernodes):
        hn.embedding = embeddings_matrix[idx]
        hn.distance_to_query = float(similarities[idx])  # cosine similarity

    return hypernodes


# ═══════════════════════════════════════════════════════════════════════════════
#  Progressive Expansion (hop-by-hop with state reuse)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ExpansionContext:
    """Mutable state for progressive hop-by-hop expansion."""
    v_q: np.ndarray
    local_triplets: List[Triplet]
    local_embeddings: Optional[np.ndarray]
    local_adjacency: Dict[str, Set[int]]
    kg: KnowledgeGraph
    H_current: List[HyperNode]
    iteration_history: List[dict]
    embedding_batch_size: int
    k: int
    n: int
    setup_timing: Dict[str, Any]


async def prepare_expansion(
    query: str,
    kg: KnowledgeGraph,
    n: int = 3,
    k: int = 50,
    max_hops: int = 10,
    embedding_batch_size: int = 256,
    neo4j_store=None,
    triplet_vdb=None,
) -> Optional[ExpansionContext]:
    """
    Shared setup for progressive expansion — done ONCE, reused across hops.
    """
    if neo4j_store is None or triplet_vdb is None:
        logger.warning("Progressive expansion requires neo4j_store and triplet_vdb")
        return None

    logger.info(f"Progressive expansion: setup (n={n}, k={k}, max_hops={max_hops})")
    setup_timing: Dict[str, Any] = {}

    t_step = asyncio.get_running_loop().time()
    query_embedding = await embed_query_text_async(query)
    v_q = query_embedding
    v_q = v_q / (np.linalg.norm(v_q) + 1e-10)
    setup_timing["embed_query_seconds"] = round(asyncio.get_running_loop().time() - t_step, 3)

    t_step = asyncio.get_running_loop().time()
    seed_results = await triplet_vdb.query_similar(v_q, top_k=n)
    setup_timing["seed_lookup_seconds"] = round(asyncio.get_running_loop().time() - t_step, 3)
    if not seed_results:
        logger.warning("No seed triplets found via pgvector")
        return None

    seed_triplets: List[Triplet] = []
    seed_entities: Set[str] = set()
    for r in seed_results:
        head = r.get("head", "")
        relation = r.get("relation", "")
        tail = r.get("tail", "")
        head_id = r.get("head_id", "")
        tail_id = r.get("tail_id", "")
        if head and relation and tail:
            seed_triplets.append(Triplet(
                head=head, relation=relation, tail=tail,
                head_id=head_id, tail_id=tail_id,
            ))
            if head_id:
                seed_entities.add(head_id)
            if tail_id:
                seed_entities.add(tail_id)

    if not seed_triplets or not seed_entities:
        logger.warning("Could not reconstruct seed triplets/entities from pgvector")
        return None

    subgraph_depth = min(max_hops, 5)
    t_step = asyncio.get_running_loop().time()
    subgraph = await _build_local_subgraph(
        seed_entity_ids=list(seed_entities),
        n_hops=subgraph_depth,
        neo4j_store=neo4j_store,
        embedding_batch_size=embedding_batch_size,
    )
    setup_timing["subgraph_seconds"] = round(asyncio.get_running_loop().time() - t_step, 3)
    setup_timing["subgraph_source"] = subgraph.source

    if not subgraph.triplets:
        logger.warning("Empty subgraph — cannot run progressive expansion")
        return None

    local_key_to_idx = {t.key: i for i, t in enumerate(subgraph.triplets)}
    seed_indices = [local_key_to_idx[st.key] for st in seed_triplets if st.key in local_key_to_idx]
    H_current = _build_seed_hypernodes(seed_triplets, seed_results, local_key_to_idx, n)

    t_step = asyncio.get_running_loop().time()
    # Always compute local triplet embeddings upfront for compositional scoring
    local_embeddings = await _ensure_local_triplet_embeddings(
        subgraph,
        embedding_batch_size,
        triplet_vdb=triplet_vdb,
    )
    if not seed_indices:
        if local_embeddings is None:
            logger.warning("Progressive expansion fallback failed — no local embeddings available")
            return None
        sims = subgraph.triplet_embeddings @ v_q
        seed_indices = np.argsort(sims)[::-1][:n].tolist()
        H_current = []

    if not H_current:
        for idx in seed_indices[:n]:
            H_current.append(HyperNode(triplet_indices=frozenset([int(idx)])))

        _score_hypernodes_compositional(H_current, subgraph.triplet_embeddings, v_q)
    setup_timing["seed_scoring_seconds"] = round(asyncio.get_running_loop().time() - t_step, 3)
    setup_timing["total_setup_seconds"] = round(
        setup_timing["embed_query_seconds"]
        + setup_timing["seed_lookup_seconds"]
        + setup_timing["subgraph_seconds"]
        + setup_timing["seed_scoring_seconds"],
        3,
    )

    iteration_history = [{
        "step": "seed",
        "label": "H_1 (Seed HyperNodes)",
        "count": len(H_current),
        "hypernodes": [
            {
                "triplets": [t.serialize() for t in hn.get_triplets(subgraph.triplets)],
                "distance_to_query": round(hn.distance_to_query, 4),
            }
            for hn in H_current
        ],
    }]

    logger.info(
        f"Progressive expansion: setup complete — "
        f"{len(seed_indices)} seeds, {len(subgraph.triplets)} local triplets"
    )

    return ExpansionContext(
        v_q=v_q,
        local_triplets=subgraph.triplets,
        local_embeddings=subgraph.triplet_embeddings,
        local_adjacency=subgraph.adjacency,
        kg=kg,
        H_current=H_current,
        iteration_history=iteration_history,
        embedding_batch_size=embedding_batch_size,
        k=k,
        n=n,
        setup_timing=setup_timing,
    )


def _score_hypernodes_compositional(
    hypernodes: List[HyperNode],
    triplet_embeddings: np.ndarray,
    v_q: np.ndarray,
) -> None:
    """
    Score hypernodes using mean of precomputed triplet embeddings (pure NumPy).
    score(H) = normalize(mean(triplet_embeddings[i] for i in H)) · v_q
    This replaces expensive embedding API calls with microsecond computation.
    """
    n_triplets = len(triplet_embeddings)
    for hn in hypernodes:
        indices = [i for i in hn.triplet_indices if i < n_triplets]
        if indices:
            hn_emb = triplet_embeddings[indices].mean(axis=0)
            norm = np.linalg.norm(hn_emb)
            if norm > 1e-10:
                hn_emb /= norm
            hn.distance_to_query = float(hn_emb @ v_q)
        else:
            hn.distance_to_query = 0.0


async def expand_one_hop(ctx: ExpansionContext, hop_number: int) -> bool:
    """
    Perform one expansion hop on ctx.H_current in-place.
    Returns True if expansion succeeded, False if exhausted.
    """
    logger.info(
        f"Progressive expansion: hop {hop_number} — "
        f"{len(ctx.H_current)} active HyperNodes"
    )

    C_cand: List[HyperNode] = []
    seen: Set[FrozenSet[int]] = set()

    for hn in ctx.H_current:
        entities = hn.get_entities(ctx.local_triplets)
        adjacent: Set[int] = set()
        for entity in entities:
            if entity in ctx.local_adjacency:
                adjacent.update(ctx.local_adjacency[entity])
        adjacent -= hn.triplet_indices

        for tau_next in adjacent:
            new_indices = hn.triplet_indices | frozenset([tau_next])
            if new_indices not in seen:
                seen.add(new_indices)
                C_cand.append(HyperNode(triplet_indices=new_indices))

    if not C_cand:
        logger.info(f"  No candidates at hop {hop_number} — expansion exhausted")
        return False

    total = len(C_cand)
    logger.info(f"  Generated {total} candidates")

    # ── Scoring: compositional only (mean of precomputed triplet embeddings) ──
    if ctx.local_embeddings is None:
        logger.error("  No local triplet embeddings available — cannot score hop %s", hop_number)
        return False
    _score_hypernodes_compositional(C_cand, ctx.local_embeddings, ctx.v_q)
    C_cand.sort(key=lambda h: h.distance_to_query, reverse=True)
    ctx.H_current = C_cand[:ctx.k]

    logger.info(
        f"  After pruning: {len(ctx.H_current)} HyperNodes "
        f"(best sim={ctx.H_current[0].distance_to_query:.4f})"
    )

    ctx.iteration_history.append({
        "step": f"hop_{hop_number}",
        "label": f"H_{hop_number} (After Expansion Hop {hop_number})",
        "candidates_before_pruning": total,
        "count": len(ctx.H_current),
        "best_distance": round(ctx.H_current[0].distance_to_query, 4),
        "hypernodes": [
            {
                "triplets": [t.serialize() for t in hn.get_triplets(ctx.local_triplets)],
                "distance_to_query": round(hn.distance_to_query, 4),
            }
            for hn in ctx.H_current
        ],
    })

    return True


def remap_to_full_kg(
    hypernodes: List[HyperNode],
    local_triplets: List[Triplet],
    kg: KnowledgeGraph,
) -> List[HyperNode]:
    """Remap local subgraph indices to full KG indices for Phase III."""
    if not kg or not getattr(kg, "relation_id_to_index", None):
        return hypernodes

    remapped: List[HyperNode] = []
    for hn in hypernodes:
        new_indices: Set[int] = set()
        for local_idx in hn.triplet_indices:
            if local_idx < len(local_triplets):
                t = local_triplets[local_idx]
                if t.relation_id in kg.relation_id_to_index:
                    new_indices.add(kg.relation_id_to_index[t.relation_id])
        if new_indices:
            remapped.append(HyperNode(
                triplet_indices=frozenset(new_indices),
                embedding=hn.embedding,
                distance_to_query=hn.distance_to_query,
            ))

    return remapped if remapped else hypernodes
