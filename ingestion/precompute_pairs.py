"""
ingestion.precompute_pairs — Precompute Adjacent Triplet Pair Embeddings
==========================================================================
After ingestion, precompute embeddings for all adjacent triplet pairs.
For triplets A and B sharing an entity, store embeddings of:
  - "A_serialized B_serialized" (A→B direction)
  - "B_serialized A_serialized" (B→A direction)

These precomputed embeddings are used during HyperNode expansion (beam search)
so we don't need to re-embed candidates during retrieval.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np

from models.schemas import Triplet
from core.llm_bridge import embed_texts_async

logger = logging.getLogger("adt_KAG")


def _pair_id(idx_a: int, idx_b: int) -> str:
    """Deterministic pair ID: sorted indices hashed."""
    return f"pair-{min(idx_a, idx_b)}-{max(idx_a, idx_b)}"


def _pair_content_ab(triplet_a: Triplet, triplet_b: Triplet) -> str:
    """Serialize pair as 'A B' concatenation."""
    return f"{triplet_a.serialize()} {triplet_b.serialize()}"


def _pair_content_ba(triplet_a: Triplet, triplet_b: Triplet) -> str:
    """Serialize pair as 'B A' concatenation."""
    return f"{triplet_b.serialize()} {triplet_a.serialize()}"


def find_adjacent_pairs(
    triplets: List[Triplet],
    entity_name_to_id: Dict[str, str],
) -> List[Tuple[int, int]]:
    """Find all pairs of triplets sharing at least one entity.

    Returns list of (idx_a, idx_b) where idx_a < idx_b.
    """
    # Build adjacency: entity_id -> set of triplet indices
    entity_to_triplets: Dict[str, Set[int]] = defaultdict(set)
    for idx, t in enumerate(triplets):
        head_id = t.head_id or entity_name_to_id.get(t.head.lower().strip(), "")
        tail_id = t.tail_id or entity_name_to_id.get(t.tail.lower().strip(), "")
        if head_id:
            entity_to_triplets[head_id].add(idx)
        if tail_id:
            entity_to_triplets[tail_id].add(idx)

    pairs: Set[Tuple[int, int]] = set()
    for entity_id, indices in entity_to_triplets.items():
        idx_list = sorted(indices)
        for i in range(len(idx_list)):
            for j in range(i + 1, len(idx_list)):
                pairs.add((idx_list[i], idx_list[j]))

    return sorted(pairs)


async def precompute_pair_embeddings(
    triplets: List[Triplet],
    entity_name_to_id: Dict[str, str],
    pair_vdb,
    embedding_batch_size: int = 256,
) -> Dict[str, any]:
    """Precompute and store embeddings for all adjacent triplet pairs.

    For each pair (A, B), stores TWO embeddings:
      - ID "pair-{a}-{b}-ab" with content "A B"
      - ID "pair-{a}-{b}-ba" with content "B A"

    Returns stats dict.
    """
    pairs = find_adjacent_pairs(triplets, entity_name_to_id)
    logger.info(f"[Precompute] Found {len(pairs)} adjacent triplet pairs")

    if not pairs:
        return {"pairs_found": 0, "embeddings_stored": 0}

    # Generate all texts to embed (both directions for each pair)
    ids: List[str] = []
    texts: List[str] = []
    metadata: List[dict] = []

    for idx_a, idx_b in pairs:
        t_a = triplets[idx_a]
        t_b = triplets[idx_b]

        # A→B direction
        ab_id = f"pair-{idx_a}-{idx_b}-ab"
        ab_text = _pair_content_ab(t_a, t_b)
        ids.append(ab_id)
        texts.append(ab_text)
        metadata.append({
            "idx_a": idx_a, "idx_b": idx_b, "direction": "ab",
            "head_a": t_a.head, "rel_a": t_a.relation, "tail_a": t_a.tail,
            "head_b": t_b.head, "rel_b": t_b.relation, "tail_b": t_b.tail,
        })

        # B→A direction
        ba_id = f"pair-{idx_a}-{idx_b}-ba"
        ba_text = _pair_content_ba(t_a, t_b)
        ids.append(ba_id)
        texts.append(ba_text)
        metadata.append({
            "idx_a": idx_a, "idx_b": idx_b, "direction": "ba",
            "head_a": t_a.head, "rel_a": t_a.relation, "tail_a": t_a.tail,
            "head_b": t_b.head, "rel_b": t_b.relation, "tail_b": t_b.tail,
        })

    logger.info(f"[Precompute] Embedding {len(texts)} pair texts...")

    # Batch embed
    all_embeddings = []
    for i in range(0, len(texts), embedding_batch_size):
        batch = texts[i: i + embedding_batch_size]
        batch_emb = await embed_texts_async(batch)
        all_embeddings.append(batch_emb)

    embeddings = np.concatenate(all_embeddings, axis=0)

    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    embeddings = embeddings / norms

    # Store in pgvector
    await pair_vdb.upsert_embeddings(ids, texts, embeddings, metadata)

    logger.info(f"[Precompute] Stored {len(ids)} pair embeddings")
    return {"pairs_found": len(pairs), "embeddings_stored": len(ids)}


async def get_precomputed_pair_embedding(
    pair_vdb,
    idx_a: int,
    idx_b: int,
    direction: str = "ab",
) -> np.ndarray | None:
    """Retrieve a precomputed pair embedding by indices and direction."""
    sorted_a, sorted_b = min(idx_a, idx_b), max(idx_a, idx_b)
    pair_id = f"pair-{sorted_a}-{sorted_b}-{direction}"

    try:
        await pair_vdb._ensure_pool()
        async with pair_vdb._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT embedding::text FROM {pair_vdb._table_name} WHERE id = $1",
                pair_id,
            )
        if row and row["embedding"]:
            emb_vals = [float(x) for x in row["embedding"].strip("[]").split(",")]
            return np.array(emb_vals, dtype=np.float32)
    except Exception as e:
        logger.debug(f"[Precompute] Could not fetch pair {pair_id}: {e}")
    return None


async def get_precomputed_pairs_bulk(
    pair_vdb,
    pair_keys: List[str],
) -> Dict[str, np.ndarray]:
    """Bulk fetch precomputed pair embeddings by their IDs."""
    if not pair_keys:
        return {}
    try:
        await pair_vdb._ensure_pool()
        async with pair_vdb._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT id, embedding::text FROM {pair_vdb._table_name} WHERE id = ANY($1::text[])",
                pair_keys,
            )
        result = {}
        for row in rows:
            if row["embedding"]:
                emb_vals = [float(x) for x in row["embedding"].strip("[]").split(",")]
                result[row["id"]] = np.array(emb_vals, dtype=np.float32)
        return result
    except Exception as e:
        logger.warning(f"[Precompute] Bulk fetch failed: {e}")
        return {}
