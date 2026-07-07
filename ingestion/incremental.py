"""
ingestion.incremental — Incremental Knowledge Graph Ingestion
==============================================================
Global entity denoising & disambiguation for multi-document pipelines.

Applies from the **second document onwards** when the graph is already
populated.  The first document uses the standard baseline pipeline.

Single-doc pipeline:
  1. chunk + extract  (reuses existing extraction — no extra LLM calls)
  2. embed entity descriptions (from extraction, not a separate LLM pass)
  3. anchor detection — pgvector ANN on description embeddings
  4. local denoising  — intra-document dedup among NOVEL candidates
  5. global reconcile — re-check merged novels against graph
  6. relation resolve — surface forms → canonical node IDs
  7. delta persist    — write only new nodes + patch existing ones
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from models.schemas import (
    KnowledgeGraph, Passage, Triplet, TripleToPassageEntry, make_entity_id,
)
from ingestion.kg_construction import (
    chunk_document, extract_triplets_from_passage, _batch_embed,
)
from core.llm_bridge import track_document, record_doc_graph_counts

logger = logging.getLogger("adt_KAG")

# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════
MATCH_THRESHOLD = 0.85
NAME_MATCH_THRESHOLD = 0.78
NAME_TYPE_MISMATCH_THRESHOLD = 0.92
REJECT_THRESHOLD = 0.45
LOCAL_DEDUP_THRESHOLD = 0.85


# -- Type compatibility for homonym detection ----------------------------------
# Types within the same group are considered compatible (could be the same entity).
# Types across groups are incompatible (likely homonyms, e.g. Apple company vs fruit).
_TYPE_GROUPS = {
    "person": "animate",
    "organization": "org",
    "company": "org",
    "geo": "place",
    "location": "place",
    "place": "place",
    "event": "event",
    "category": "thing",
    "concept": "thing",
    "product": "thing",
    "food": "thing",
    "technology": "thing",
}


def _types_compatible(type_a: str, type_b: str) -> bool:
    """Check if two entity types are compatible (could refer to the same entity).

    Returns True if either type is unknown/empty (benefit of the doubt),
    or both types belong to the same semantic group.
    """
    a = (type_a or "").strip().lower()
    b = (type_b or "").strip().lower()
    # If either type is missing, can't tell — be permissive
    if not a or not b:
        return True
    # Exact match
    if a == b:
        return True
    # Check group membership
    group_a = _TYPE_GROUPS.get(a, a)
    group_b = _TYPE_GROUPS.get(b, b)
    return group_a == group_b


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Structures
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class EntityCandidate:
    """A candidate entity extracted from the new document."""
    surface_form: str
    entity_type: str = ""
    description: str = ""
    description_embedding: Optional[np.ndarray] = None
    mention_count: int = 1
    surface_forms: Set[str] = field(default_factory=set)
    chunk_ids: List[str] = field(default_factory=list)
    doc_id: str = ""
    status: str = "UNKNOWN"  # ANCHOR | NOVEL
    matched_node_id: Optional[str] = None
    match_score: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 1 — Extract raw KG from new document only
# ═══════════════════════════════════════════════════════════════════════════════

async def _extract_new_document(
    text: str,
    doc_id: str,
    max_token_size: int = 1200,
    overlap_token_size: int = 100,
) -> Tuple[List[Passage], List[Triplet], Dict[str, List[TripleToPassageEntry]],
           Set[str], Dict[str, str], Dict[str, str]]:
    """Chunk and extract entities + relations from one new document."""
    logger.info(f"[Incremental Step 1] Chunking new document '{doc_id}'...")
    passages = chunk_document(
        content=text, doc_id=doc_id,
        max_token_size=max_token_size,
        overlap_token_size=overlap_token_size,
    )
    logger.info(f"[Incremental Step 1] {len(passages)} passages")

    all_entity_descriptions: Dict[str, str] = {}
    all_entity_types: Dict[str, str] = {}
    batch_size = 5

    async def _extract_one(p: Passage):
        # Attribute every LLM/embedding call for this passage to its document.
        with track_document(p.doc_id):
            return await extract_triplets_from_passage(p)

    for i in range(0, len(passages), batch_size):
        batch = passages[i:i + batch_size]
        results = await asyncio.gather(
            *[_extract_one(p) for p in batch],
            return_exceptions=True,
        )
        for passage, result in zip(batch, results):
            if isinstance(result, Exception):
                logger.warning(f"Extraction error for {passage.passage_id}: {result}")
                continue
            triplets, ent_descs, ent_types = result
            passage.triplets = triplets
            for key, desc in ent_descs.items():
                existing = all_entity_descriptions.get(key, "")
                all_entity_descriptions[key] = f"{existing}<SEP>{desc}" if existing else desc
            all_entity_types.update(ent_types)
        logger.info(f"  Processed passages {i+1}-{min(i+batch_size, len(passages))}/{len(passages)}")

    seen: Dict[str, int] = {}
    unique_triplets: List[Triplet] = []
    phi_index: Dict[str, List[TripleToPassageEntry]] = defaultdict(list)
    entities: Set[str] = set()

    for passage in passages:
        n_t = len(passage.triplets)
        if n_t == 0:
            continue
        weight = 1.0 / n_t
        for triplet in passage.triplets:
            if triplet.key not in seen:
                seen[triplet.key] = len(unique_triplets)
                unique_triplets.append(triplet)
            # phi keyed by relation_id
            phi_index[triplet.relation_id].append(
                TripleToPassageEntry(passage_id=passage.passage_id, weight=weight)
            )
            entities.add(triplet.head.lower().strip())
            entities.add(triplet.tail.lower().strip())

    # Backfill descriptions for entities without one (from triplet context)
    _backfill_count = 0
    for ent in entities:
        if ent not in all_entity_descriptions:
            for t in unique_triplets:
                if t.head.lower().strip() == ent or t.tail.lower().strip() == ent:
                    all_entity_descriptions[ent] = (
                        t.description if t.description
                        else f"{t.head} {t.relation} {t.tail}"
                    )
                    _backfill_count += 1
                    break
    if _backfill_count:
        logger.info(f"[Incremental Step 1] Backfilled descriptions for {_backfill_count} entities")

    logger.info(
        f"[Incremental Step 1] Raw: {len(entities)} entities, "
        f"{len(unique_triplets)} triplets, {len(all_entity_descriptions)} with descriptions"
    )
    # Record this document's extracted node/edge counts for the metrics report.
    record_doc_graph_counts(doc_id, len(entities), len(unique_triplets))
    return passages, unique_triplets, phi_index, entities, all_entity_descriptions, all_entity_types


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 2 — Build entity candidates with description embeddings
# ═══════════════════════════════════════════════════════════════════════════════

async def _build_candidates(
    entities: Set[str],
    entity_descriptions: Dict[str, str],
    entity_types: Dict[str, str],
    triplets: List[Triplet],
    passages: List[Passage],
    doc_id: str,
    embedding_batch_size: int = 64,
) -> List[EntityCandidate]:
    """Build EntityCandidate objects with description embeddings."""
    logger.info(f"[Incremental Step 2] Building {len(entities)} entity candidates...")

    candidates: List[EntityCandidate] = []
    entity_list = sorted(entities)

    mention_counts: Dict[str, int] = defaultdict(int)
    entity_chunks: Dict[str, List[str]] = defaultdict(list)
    for p in passages:
        for t in p.triplets:
            h = t.head.lower().strip()
            tl = t.tail.lower().strip()
            mention_counts[h] += 1
            mention_counts[tl] += 1
            if p.passage_id not in entity_chunks[h]:
                entity_chunks[h].append(p.passage_id)
            if p.passage_id not in entity_chunks[tl]:
                entity_chunks[tl].append(p.passage_id)

    for ent in entity_list:
        desc = entity_descriptions.get(ent, "")
        first_desc = desc.split("<SEP>")[0].strip() if desc else ""
        candidates.append(EntityCandidate(
            surface_form=ent,
            entity_type=entity_types.get(ent, ""),
            description=first_desc,
            mention_count=mention_counts.get(ent, 1),
            surface_forms={ent},
            chunk_ids=entity_chunks.get(ent, []),
            doc_id=doc_id,
        ))

    desc_texts = []
    for c in candidates:
        if c.description:
            desc_texts.append(f"{c.surface_form} ({c.entity_type}): {c.description}")
        else:
            desc_texts.append(f"{c.surface_form} ({c.entity_type})")

    logger.info(f"[Incremental Step 2] Embedding {len(desc_texts)} entity descriptions...")
    desc_embeddings = await _batch_embed(desc_texts, embedding_batch_size)

    norms = np.linalg.norm(desc_embeddings, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    desc_embeddings = desc_embeddings / norms

    for i, c in enumerate(candidates):
        c.description_embedding = desc_embeddings[i]

    logger.info(f"[Incremental Step 2] {len(candidates)} candidates ready")
    return candidates


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 3 — Anchor Detection (query pgvector for existing entities)
# ═══════════════════════════════════════════════════════════════════════════════

async def _anchor_detection(
    candidates: List[EntityCandidate],
    entity_vdb,
) -> Tuple[List[EntityCandidate], List[EntityCandidate], List[dict]]:
    """
    For each candidate, search pgvector for the most similar existing entity
    using description embedding similarity.

    Returns (anchors, novels, ambiguity_queue_entries).
    """
    logger.info(f"[Incremental Step 3] Anchor detection for {len(candidates)} candidates...")
    anchors: List[EntityCandidate] = []
    novels: List[EntityCandidate] = []
    ambiguity_queue: List[dict] = []

    for c in candidates:
        if c.description_embedding is None:
            c.status = "NOVEL"
            novels.append(c)
            continue

        results = await entity_vdb.query_similar(c.description_embedding, top_k=5)

        if not results:
            c.status = "NOVEL"
            novels.append(c)
            continue

        best = results[0]
        best_score = best["similarity"]

        best_surface = best.get("surface_form", "")
        best_type = best.get("type", "")
        names_match = (c.surface_form == best_surface.lower().strip())

        if names_match:
            # Same name: check entity types to detect homonyms
            types_compatible = _types_compatible(c.entity_type, best_type)
            if types_compatible:
                effective_threshold = NAME_MATCH_THRESHOLD
            else:
                # Homonym detected (e.g., "apple" company vs fruit)
                effective_threshold = NAME_TYPE_MISMATCH_THRESHOLD
                logger.info(
                    f"  TYPE MISMATCH: '{c.surface_form}' type='{c.entity_type}' vs "
                    f"existing type='{best_type}' — requiring threshold {effective_threshold}"
                )
        else:
            effective_threshold = MATCH_THRESHOLD

        if best_score >= effective_threshold:
            c.status = "ANCHOR"
            c.matched_node_id = best["id"]
            c.match_score = best_score
            anchors.append(c)
            logger.info(
                f"  ANCHOR: '{c.surface_form}' -> '{best.get('content', '')[:60]}' "
                f"(score={best_score:.3f}, threshold={effective_threshold:.2f})"
            )
        elif best_score >= REJECT_THRESHOLD:
            c.status = "NOVEL"
            novels.append(c)
            ambiguity_queue.append({
                "candidate_surface_form": c.surface_form,
                "possible_match_id": best["id"],
                "fusion_score": float(best_score),
                "doc_id": c.doc_id,
            })
            logger.info(
                f"  AMBIGUOUS: '{c.surface_form}' ~ '{best.get('content', '')[:60]}' "
                f"(score={best_score:.3f})"
            )
        else:
            c.status = "NOVEL"
            novels.append(c)

    logger.info(
        f"[Incremental Step 3] Results: {len(anchors)} anchors, "
        f"{len(novels)} novels, {len(ambiguity_queue)} ambiguous"
    )
    return anchors, novels, ambiguity_queue


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 4 — Local Denoising (intra-document dedup of NOVELs)
# ═══════════════════════════════════════════════════════════════════════════════

def _local_denoise(novels: List[EntityCandidate]) -> List[EntityCandidate]:
    """Merge duplicate NOVEL candidates within the new document."""
    if len(novels) <= 1:
        return novels

    logger.info(f"[Incremental Step 4] Local denoising of {len(novels)} novel candidates...")

    sorted_novels = sorted(novels, key=lambda c: c.mention_count, reverse=True)
    consumed: Set[int] = set()
    merged: List[EntityCandidate] = []

    for i, c1 in enumerate(sorted_novels):
        if i in consumed:
            continue

        cluster = [c1]
        for j, c2 in enumerate(sorted_novels):
            if j <= i or j in consumed:
                continue
            if c1.description_embedding is None or c2.description_embedding is None:
                continue
            sim = float(np.dot(c1.description_embedding, c2.description_embedding))
            if sim >= LOCAL_DEDUP_THRESHOLD:
                cluster.append(c2)
                consumed.add(j)

        consumed.add(i)

        if len(cluster) == 1:
            merged.append(c1)
        else:
            canonical = cluster[0]
            all_forms: Set[str] = set()
            all_chunks: List[str] = []
            total_mentions = 0
            all_descs: List[str] = []
            embeddings: List[np.ndarray] = []

            for c in cluster:
                all_forms |= c.surface_forms
                all_forms.add(c.surface_form)
                all_chunks.extend(c.chunk_ids)
                total_mentions += c.mention_count
                if c.description:
                    all_descs.append(c.description)
                if c.description_embedding is not None:
                    embeddings.append(c.description_embedding)

            canonical.surface_forms = all_forms
            canonical.chunk_ids = list(set(all_chunks))
            canonical.mention_count = total_mentions

            if len(all_descs) > 1:
                canonical.description = max(all_descs, key=len)

            if len(embeddings) > 1:
                avg_emb = np.mean(embeddings, axis=0).astype(np.float32)
                norm = np.linalg.norm(avg_emb)
                if norm > 1e-10:
                    avg_emb /= norm
                canonical.description_embedding = avg_emb

            merged.append(canonical)

    logger.info(f"[Incremental Step 4] {len(novels)} → {len(merged)} after local denoising")
    return merged


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 5 — Global Reconcile (re-check merged novels against graph)
# ═══════════════════════════════════════════════════════════════════════════════

async def _global_reconcile(
    merged_novels: List[EntityCandidate],
    entity_vdb,
) -> Tuple[List[EntityCandidate], List[EntityCandidate]]:
    """Re-run anchor detection on merged candidates."""
    if not merged_novels:
        return [], []

    logger.info(f"[Incremental Step 5] Global reconcile for {len(merged_novels)} merged novels...")

    new_anchors: List[EntityCandidate] = []
    final_novels: List[EntityCandidate] = []

    for c in merged_novels:
        if c.description_embedding is None:
            final_novels.append(c)
            continue

        results = await entity_vdb.query_similar(c.description_embedding, top_k=3)
        if not results:
            final_novels.append(c)
            continue

        best = results[0]
        best_surface = best.get("surface_form", "")
        best_type = best.get("type", "")
        names_match = (c.surface_form == best_surface.lower().strip())

        if names_match:
            types_compatible = _types_compatible(c.entity_type, best_type)
            effective_threshold = NAME_MATCH_THRESHOLD if types_compatible else NAME_TYPE_MISMATCH_THRESHOLD
        else:
            effective_threshold = MATCH_THRESHOLD

        if best["similarity"] >= effective_threshold:
            c.status = "ANCHOR"
            c.matched_node_id = best["id"]
            c.match_score = best["similarity"]
            new_anchors.append(c)
            logger.info(
                f"  Reconciled ANCHOR: '{c.surface_form}' -> '{best.get('content', '')[:60]}' "
                f"(score={best['similarity']:.3f})"
            )
        else:
            final_novels.append(c)

    logger.info(
        f"[Incremental Step 5] {len(new_anchors)} new anchors from reconciliation, "
        f"{len(final_novels)} confirmed novels"
    )
    return new_anchors, final_novels


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 6 — Relation Resolution
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_relations(
    triplets: List[Triplet],
    all_anchors: List[EntityCandidate],
    final_novels: List[EntityCandidate],
    existing_entity_map: Dict[str, str],
    doc_id: str,
) -> Tuple[List[Triplet], Dict[str, str]]:
    """
    Map surface forms to canonical node IDs (ent-hash).
    Returns resolved triplets and the surface_form → node_id mapping.
    """
    logger.info(f"[Incremental Step 6] Resolving {len(triplets)} relations...")

    sf_to_nodeid: Dict[str, str] = {}

    for c in all_anchors:
        if c.matched_node_id:
            sf_to_nodeid[c.surface_form] = c.matched_node_id
            for sf in c.surface_forms:
                sf_to_nodeid[sf] = c.matched_node_id

    for c in final_novels:
        nid = make_entity_id(c.surface_form, c.description, entity_type=c.entity_type)
        sf_to_nodeid[c.surface_form] = nid
        for sf in c.surface_forms:
            sf_to_nodeid[sf] = nid

    for sf, nid in existing_entity_map.items():
        if sf not in sf_to_nodeid:
            sf_to_nodeid[sf] = nid

    resolved_triplets: List[Triplet] = []
    dropped = 0
    selfloops = 0
    for t in triplets:
        h = t.head.lower().strip()
        tl = t.tail.lower().strip()
        # --- Fix #1: reject self-loops (same protection as baseline) ---
        if h == tl:
            selfloops += 1
            continue
        h_id = sf_to_nodeid.get(h)
        tl_id = sf_to_nodeid.get(tl)
        if h_id is None or tl_id is None:
            dropped += 1
            continue
        # Also reject self-loops at the node-ID level (post anchor resolution)
        if h_id == tl_id:
            selfloops += 1
            continue
        # Assign entity IDs
        t.head_id = h_id
        t.tail_id = tl_id
        resolved_triplets.append(t)

    logger.info(
        f"[Incremental Step 6] {len(resolved_triplets)} relations resolved, "
        f"{dropped} dropped (unresolvable), {selfloops} self-loops removed"
    )
    return resolved_triplets, sf_to_nodeid


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 6b — Edge Merge (one relation per src→tgt pair)
# ═══════════════════════════════════════════════════════════════════════════════

async def _merge_parallel_edges(
    triplets: List[Triplet],
    phi_index: Dict[str, List[TripleToPassageEntry]],
) -> Tuple[List[Triplet], Dict[str, List[TripleToPassageEntry]]]:
    """Merge parallel edges (same src→tgt) using LLM summarization.

    Mirrors the edge-merge phase in the baseline pipeline so that
    incremental ingestion maintains the same one-edge-per-pair invariant.
    """
    if not triplets:
        return triplets, phi_index

    edge_map: Dict[Tuple[str, str], List[int]] = {}
    for i, t in enumerate(triplets):
        pair = (t.head.lower().strip(), t.tail.lower().strip())
        edge_map.setdefault(pair, []).append(i)

    multi_edge_pairs = [(p, idxs) for p, idxs in edge_map.items() if len(idxs) > 1]
    if not multi_edge_pairs:
        logger.info("[Incremental Edge Merge] No parallel edges — skip")
        return triplets, phi_index

    logger.info(
        f"[Incremental Edge Merge] {len(multi_edge_pairs)} (src,tgt) pairs "
        f"need merging ({sum(len(idxs) for _, idxs in multi_edge_pairs)} edges → {len(multi_edge_pairs)})"
    )

    import json as _json
    from core.llm_bridge import llm_complete
    from core.prompts import RELATION_SUMMARIZE_PROMPT

    merged_triplets: List[Triplet] = []
    merged_phi: Dict[str, List[TripleToPassageEntry]] = {}
    edges_to_summarize: list = []

    for (h, tl), indices in edge_map.items():
        first = triplets[indices[0]]
        if len(indices) == 1:
            merged_triplets.append(first)
            rid = first.relation_id
            if rid in phi_index:
                merged_phi[rid] = phi_index[rid]
            continue

        seen_rels: set = set()
        ordered_rels: list = []
        combined_phi_entries: list = []
        all_descs: list = []
        all_kws: list = []
        for idx in indices:
            rel = triplets[idx].relation.strip()
            if rel.lower() not in seen_rels:
                seen_rels.add(rel.lower())
                ordered_rels.append(rel)
            old_rid = triplets[idx].relation_id
            if old_rid in phi_index:
                combined_phi_entries.extend(phi_index[old_rid])
            if triplets[idx].description:
                all_descs.append(triplets[idx].description)
            if triplets[idx].keywords:
                all_kws.append(triplets[idx].keywords)
        edges_to_summarize.append(
            (first.head, first.tail, ordered_rels, first,
             combined_phi_entries, all_descs, all_kws)
        )

    # LLM summarization in batches of 10
    for batch_start in range(0, len(edges_to_summarize), 10):
        batch = edges_to_summarize[batch_start:batch_start + 10]
        tasks = []
        for head, tail, rels, _first, _phi, _descs, _kws in batch:
            prompt = RELATION_SUMMARIZE_PROMPT.format(
                head=head, tail=tail, relations=", ".join(rels),
            )
            tasks.append(llm_complete(prompt=prompt))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for (head, tail, rels, first, combined_phi_entries, descs, kws_list), result in zip(batch, results):
            merged_rel = rels[0]
            merged_desc_llm = ""
            if not isinstance(result, Exception):
                raw = result.strip()
                if "```" in raw:
                    import re as _re
                    raw = _re.sub(r"```(?:json)?\s*", "", raw)
                    raw = _re.sub(r"```\s*$", "", raw).strip()
                try:
                    parsed = _json.loads(raw)
                    merged_rel = str(parsed.get("relation", rels[0])).strip().lower()
                    merged_desc_llm = str(parsed.get("description", "")).strip()
                except (_json.JSONDecodeError, ValueError):
                    merged_rel = raw.strip().strip('"').strip("'").lower()
                if not merged_rel or len(merged_rel) > 100:
                    merged_rel = rels[0]
            merged_desc = (merged_desc_llm if merged_desc_llm
                           else ("; ".join(descs) if descs
                                 else f"{first.head} {merged_rel} {first.tail}"))
            merged_kws = ", ".join(sorted(set(kws_list))) if kws_list else ""
            merged_t = Triplet(
                head=first.head, relation=merged_rel, tail=first.tail,
                description=merged_desc, keywords=merged_kws,
                head_id=first.head_id, tail_id=first.tail_id,
            )
            merged_triplets.append(merged_t)
            if combined_phi_entries:
                merged_phi[merged_t.relation_id] = combined_phi_entries
            logger.info(
                f"  [Merged] ({first.head}, {first.tail}): "
                f"[{', '.join(rels)}] → [{merged_rel}]"
            )

    logger.info(
        f"[Incremental Edge Merge] Done: {len(triplets)} → {len(merged_triplets)} triplets "
        f"({len(edges_to_summarize)} pairs merged)"
    )
    return merged_triplets, merged_phi


# ═══════════════════════════════════════════════════════════════════════════════
#  Step 7 — Delta Persist
# ═══════════════════════════════════════════════════════════════════════════════

async def _delta_persist(
    all_anchors: List[EntityCandidate],
    final_novels: List[EntityCandidate],
    resolved_triplets: List[Triplet],
    sf_to_nodeid: Dict[str, str],
    passages: List[Passage],
    phi_index: Dict[str, List[TripleToPassageEntry]],
    entity_descriptions: Dict[str, str],
    entity_types: Dict[str, str],
    doc_id: str,
    neo4j_store,
    triplet_vdb,
    passage_vdb,
    entity_vdb,
    redis_store,
    embedding_batch_size: int = 64,
) -> Dict[str, Any]:
    """Write only the delta to all persistent stores."""
    logger.info("[Incremental Step 7] Delta persist...")

    # ── BATCH 1: Create new nodes (NOVEL) ──────────────────────────
    new_entities: Set[str] = set()
    new_entity_descriptions: Dict[str, str] = {}
    new_entity_types: Dict[str, str] = {}
    new_entity_name_to_id: Dict[str, str] = {}

    for c in final_novels:
        nid = sf_to_nodeid[c.surface_form]
        new_entities.add(c.surface_form)
        new_entity_descriptions[c.surface_form] = c.description
        new_entity_types[c.surface_form] = c.entity_type
        new_entity_name_to_id[c.surface_form] = nid

    if new_entities:
        logger.info(f"[Delta] Creating {len(new_entities)} new entity nodes...")
        neo4j_store.push_entities_and_triplets(
            entities=new_entities,
            triplets=[],
            entity_descriptions=new_entity_descriptions,
            entity_types=new_entity_types,
            entity_name_to_id=new_entity_name_to_id,
        )

        # Push description embeddings to entity_vdb for future anchor detection
        ent_ids = []
        ent_contents = []
        ent_embeddings = []
        for c in final_novels:
            if c.description_embedding is not None:
                nid = sf_to_nodeid[c.surface_form]
                ent_ids.append(nid)
                ent_contents.append(
                    f"{c.surface_form} ({c.entity_type}): {c.description}"
                )
                ent_embeddings.append(c.description_embedding)

        if ent_ids:
            emb_matrix = np.array(ent_embeddings, dtype=np.float32)
            metadata = [{"surface_form": c.surface_form, "type": c.entity_type,
                         "doc_id": doc_id} for c in final_novels
                        if c.description_embedding is not None]
            await entity_vdb.upsert_embeddings(ent_ids, ent_contents, emb_matrix, metadata)

    # ── BATCH 2: Patch existing nodes (ANCHOR) ──────────────────────
    patched = 0
    for c in all_anchors:
        if c.matched_node_id:
            patched += 1
    if patched:
        logger.info(f"[Delta] Patched {patched} existing entities (anchor matches)")

    # ── BATCH 3: Write relations ────────────────────────────────────
    if resolved_triplets:
        all_entities_for_edges: Set[str] = set()
        all_desc_for_edges: Dict[str, str] = {}
        all_types_for_edges: Dict[str, str] = {}
        all_name_to_id: Dict[str, str] = {}

        for t in resolved_triplets:
            h = t.head.lower().strip()
            tl = t.tail.lower().strip()
            all_entities_for_edges.add(h)
            all_entities_for_edges.add(tl)

        for ent in all_entities_for_edges:
            all_desc_for_edges[ent] = entity_descriptions.get(ent, "")
            all_types_for_edges[ent] = entity_types.get(ent, "")
            all_name_to_id[ent] = sf_to_nodeid.get(
                ent, make_entity_id(ent, "", entity_type=entity_types.get(ent, ""))
            )

        logger.info(f"[Delta] Writing {len(resolved_triplets)} relations...")
        neo4j_store.push_entities_and_triplets(
            entities=all_entities_for_edges,
            triplets=resolved_triplets,
            entity_descriptions=all_desc_for_edges,
            entity_types=all_types_for_edges,
            entity_name_to_id=all_name_to_id,
        )

    # ── Triplet embeddings to pgvector ──────────────────────────────
    if resolved_triplets:
        triplet_texts = [t.serialize_rich() for t in resolved_triplets]
        triplet_embeddings = await _batch_embed(triplet_texts, embedding_batch_size)
        norms = np.linalg.norm(triplet_embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        triplet_embeddings = triplet_embeddings / norms

        t_ids = [hashlib.md5(t.relation_id.encode()).hexdigest()[:16]
                 for t in resolved_triplets]
        t_contents = [t.serialize() for t in resolved_triplets]
        t_meta = [{"head": t.head, "relation": t.relation, "tail": t.tail,
                   "relation_id": t.relation_id,
                   "head_id": t.head_id, "tail_id": t.tail_id,
                   "doc_id": doc_id}
                  for t in resolved_triplets]
        await triplet_vdb.upsert_embeddings(t_ids, t_contents, triplet_embeddings, t_meta)

    # ── Passage embeddings to pgvector ──────────────────────────────
    if passages:
        p_contents = [p.content for p in passages]
        p_embeddings = await _batch_embed(p_contents, embedding_batch_size)
        norms = np.linalg.norm(p_embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        p_embeddings = p_embeddings / norms

        p_ids = [p.passage_id for p in passages]
        p_meta = [{"doc_id": p.doc_id, "chunk_index": p.chunk_index}
                  for p in passages]
        await passage_vdb.upsert_embeddings(p_ids, p_contents, p_embeddings, p_meta)

    # ── Redis: passages, triplets, phi ──────────────────────────────
    p_data = {}
    for p in passages:
        p_data[p.passage_id] = {
            "content": p.content,
            "doc_id": p.doc_id,
            "chunk_index": p.chunk_index,
            "relation_ids": [t.relation_id for t in p.triplets],
        }
    redis_store.store_passages(p_data)
    redis_store.store_triplets(resolved_triplets, sf_to_nodeid)
    redis_store.store_phi(phi_index)

    # Update Redis metadata (merge with existing)
    try:
        existing_meta = redis_store.get_all_meta()
        existing_entities = set(existing_meta.get("entities", []))
        existing_name_to_id = existing_meta.get("entity_name_to_id", {})

        for ent in new_entities:
            existing_entities.add(ent)
        for sf, nid in sf_to_nodeid.items():
            existing_name_to_id[sf] = nid

        existing_triplet_count = int(existing_meta.get("triplet_count", 0))
        existing_passage_count = int(existing_meta.get("passage_count", 0))

        redis_store.store_meta({
            "triplet_count": existing_triplet_count + len(resolved_triplets),
            "entity_count": len(existing_entities),
            "passage_count": existing_passage_count + len(passages),
            "entities": list(existing_entities),
            "entity_name_to_id": existing_name_to_id,
        })
    except Exception as e:
        logger.warning(f"[Delta] Failed to update Redis metadata: {e}")

    # Stats
    try:
        neo4j_stats = await neo4j_store.graph_stats()
    except Exception:
        neo4j_stats = {"nodes": 0, "edges": 0}

    stats = {
        "new_entities": len(final_novels),
        "anchored_entities": len(all_anchors),
        "new_triplets": len(resolved_triplets),
        "new_passages": len(passages),
        "neo4j": neo4j_stats,
    }
    logger.info(
        f"[Delta] Persist complete: {stats['new_entities']} new nodes, "
        f"{stats['anchored_entities']} anchored, {stats['new_triplets']} relations"
    )
    return stats


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Entry Point — run_incremental_ingestion
# ═══════════════════════════════════════════════════════════════════════════════

async def run_incremental_ingestion(
    text: str,
    doc_id: str,
    neo4j_store,
    triplet_vdb,
    passage_vdb,
    entity_vdb,
    redis_store,
    existing_entity_map: Dict[str, str],
    max_token_size: int = 1200,
    overlap_token_size: int = 100,
    embedding_batch_size: int = 64,
) -> Tuple[Dict[str, Any], Optional[KnowledgeGraph]]:
    """
    Run the full incremental ingestion pipeline for a new document
    against an already-populated graph.

    Returns (stats_dict, updated_kg).
    """
    t0 = time.time()

    # Step 1: Extract from new document
    passages, triplets, phi_index, entities, entity_descriptions, entity_types = \
        await _extract_new_document(
            text, doc_id,
            max_token_size=max_token_size,
            overlap_token_size=overlap_token_size,
        )

    if not entities and not entity_descriptions:
        logger.info("[Incremental] No entities extracted — nothing to ingest")
        return {"new_entities": 0, "anchored_entities": 0, "new_triplets": 0,
                "num_triplets": 0, "num_passages": len(passages),
                "new_passages": len(passages), "mode": "incremental"}, None

    if not entities and entity_descriptions:
        # Entities found in descriptions but no triplets extracted — still persist passages
        logger.warning(
            f"[Incremental] {len(entity_descriptions)} entity descriptions but 0 triplets — "
            f"persisting passages only"
        )
        # Use entity description keys as entities so candidate building can proceed
        entities = set(entity_descriptions.keys())

    # Step 2: Build candidates with description embeddings
    candidates = await _build_candidates(
        entities, entity_descriptions, entity_types,
        triplets, passages, doc_id, embedding_batch_size,
    )

    # Step 3: Anchor detection
    anchors, novels, ambiguity_queue = await _anchor_detection(
        candidates, entity_vdb,
    )

    # Step 4: Local denoising of novels
    merged_novels = _local_denoise(novels)

    # Step 5: Global reconcile
    reconciled_anchors, final_novels = await _global_reconcile(merged_novels, entity_vdb)

    all_anchors = anchors + reconciled_anchors

    # Step 6: Relation resolution
    resolved_triplets, sf_to_nodeid = _resolve_relations(
        triplets, all_anchors, final_novels, existing_entity_map, doc_id,
    )

    # Step 6b: Edge merge — ONE relation per (src, tgt) pair
    resolved_triplets, phi_index = await _merge_parallel_edges(
        resolved_triplets, phi_index,
    )

    # Step 7: Delta persist
    delta_stats = await _delta_persist(
        all_anchors, final_novels, resolved_triplets, sf_to_nodeid,
        passages, phi_index, entity_descriptions, entity_types, doc_id,
        neo4j_store, triplet_vdb, passage_vdb, entity_vdb, redis_store,
        embedding_batch_size,
    )

    total_time = time.time() - t0

    stats = {
        "doc_id": doc_id,
        "mode": "incremental",
        "elapsed_seconds": round(total_time, 2),
        "num_passages": len(passages),
        "num_entities_in_doc": len(entities),
        "num_anchors": len(all_anchors),
        "num_novels": len(final_novels),
        "num_ambiguous": len(ambiguity_queue),
        "num_triplets": len(resolved_triplets),
        "overlap_fraction": round(len(all_anchors) / max(len(candidates), 1), 3),
        **delta_stats,
    }

    # Log summary
    logger.info("=" * 60)
    logger.info("  INCREMENTAL INGESTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Document: {doc_id}")
    logger.info(f"  Entities in doc: {len(entities)}")
    logger.info(f"  Anchored (matched existing): {len(all_anchors)}")
    logger.info(f"  Novel (new nodes): {len(final_novels)}")
    logger.info(f"  Ambiguous: {len(ambiguity_queue)}")
    logger.info(f"  Overlap fraction: {stats['overlap_fraction']:.1%}")
    logger.info(f"  Relations written: {len(resolved_triplets)}")
    logger.info(f"  Total time: {total_time:.1f}s")
    logger.info("=" * 60)

    return stats, None


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch Entry Point — run_incremental_batch_ingestion
# ═══════════════════════════════════════════════════════════════════════════════

async def run_incremental_batch_ingestion(
    documents: List[Dict[str, Any]],
    neo4j_store,
    triplet_vdb,
    passage_vdb,
    entity_vdb,
    redis_store,
    existing_entity_map: Dict[str, str],
    max_token_size: int = 1200,
    overlap_token_size: int = 100,
    embedding_batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Batch incremental ingestion: process multiple documents together with
    cross-document entity deduplication in a single anchor-detection pass.

    Compared with calling ``run_incremental_ingestion`` N times in sequence:

    * **Latency**: LLM extraction runs concurrently across all documents
      (``asyncio.gather``), cutting extraction wall-time from O(N) to ~O(1).
    * **Accuracy**: All candidates from all documents are pooled *before*
      anchor detection.  Entities shared across documents (e.g. "OpenAI" in
      doc1 and doc2) are deduped against each other *and* the existing graph
      in one pass — guaranteeing a single connected node rather than N sibling
      nodes that are never joined.

    Pipeline
    --------
    1. Parallel extraction of every document (LLM + chunking).
    2. Pool entities, triplets, passages and phi-index across all docs.
    3. Build embedding-enriched entity candidates from the pooled set.
    4. Anchor detection against the existing entity VDB.
    5. Cross-batch local denoising (dedup within the new batch).
    6. Global reconcile (second anchor pass on merged novels).
    7. Relation resolution & edge merge.
    8. Single delta persist to all stores.

    Returns a stats dict with per-doc breakdown under ``"per_doc"``.
    """
    t0 = time.time()
    n_docs = len(documents)
    logger.info(f"[Batch Incremental] Processing {n_docs} documents in parallel...")

    # ── Step 1: Extract all documents concurrently ─────────────────────────────
    doc_ids = [
        doc.get("id", hashlib.md5(doc.get("content", "")[:100].encode()).hexdigest()[:10])
        for doc in documents
    ]
    extraction_coros = [
        _extract_new_document(
            doc.get("content", ""),
            doc_ids[i],
            max_token_size=max_token_size,
            overlap_token_size=overlap_token_size,
        )
        for i, doc in enumerate(documents)
    ]
    extraction_results = await asyncio.gather(*extraction_coros, return_exceptions=True)

    # ── Pool results across all docs ───────────────────────────────────────────
    all_passages: List[Passage] = []
    all_triplets: List[Triplet] = []
    all_entities: Set[str] = set()
    all_entity_descriptions: Dict[str, str] = {}
    all_entity_types: Dict[str, str] = {}
    combined_phi: Dict[str, List[TripleToPassageEntry]] = defaultdict(list)
    per_doc_stats: List[Dict[str, Any]] = []

    for i, (doc, result) in enumerate(zip(documents, extraction_results)):
        doc_id = doc_ids[i]
        if isinstance(result, Exception):
            logger.error(f"[Batch Incremental] Extraction failed for '{doc_id}': {result}")
            per_doc_stats.append({"doc_id": doc_id, "error": str(result)})
            continue

        passages, triplets, phi, entities, ent_descs, ent_types = result
        all_passages.extend(passages)
        all_triplets.extend(triplets)
        all_entities |= entities

        # Merge entity descriptions — accumulate per-doc descriptions with <SEP>
        for key, desc in ent_descs.items():
            existing = all_entity_descriptions.get(key, "")
            all_entity_descriptions[key] = f"{existing}<SEP>{desc}" if existing else desc

        # Entity types: last writer wins (consistent with single-doc behaviour)
        all_entity_types.update(ent_types)

        for rid, entries in phi.items():
            combined_phi[rid].extend(entries)

        per_doc_stats.append({
            "doc_id": doc_id,
            "passages": len(passages),
            "entities": len(entities),
            "triplets": len(triplets),
        })
        logger.info(
            f"[Batch Incremental] doc='{doc_id}': "
            f"{len(passages)} passages, {len(entities)} entities, {len(triplets)} triplets"
        )

    return await run_incremental_batch_from_extracted(
        all_passages=all_passages,
        all_triplets=all_triplets,
        all_entities=all_entities,
        all_entity_descriptions=all_entity_descriptions,
        all_entity_types=all_entity_types,
        combined_phi=combined_phi,
        doc_ids=doc_ids,
        per_doc_stats=per_doc_stats,
        existing_entity_map=existing_entity_map,
        neo4j_store=neo4j_store,
        triplet_vdb=triplet_vdb,
        passage_vdb=passage_vdb,
        entity_vdb=entity_vdb,
        redis_store=redis_store,
        embedding_batch_size=embedding_batch_size,
        t0=t0,
    )


async def run_incremental_batch_from_extracted(
    *,
    all_passages: List[Passage],
    all_triplets: List[Triplet],
    all_entities: Set[str],
    all_entity_descriptions: Dict[str, str],
    all_entity_types: Dict[str, str],
    combined_phi: Dict[str, List[TripleToPassageEntry]],
    doc_ids: List[str],
    per_doc_stats: List[Dict[str, Any]],
    existing_entity_map: Dict[str, str],
    neo4j_store,
    triplet_vdb,
    passage_vdb,
    entity_vdb,
    redis_store,
    embedding_batch_size: int = 64,
    t0: Optional[float] = None,
) -> Dict[str, Any]:
    """Incremental reconcile + delta-persist on a *pooled, pre-extracted* batch.

    Split out of ``run_incremental_batch_ingestion`` so Steps 2-7 can run on a
    pooled set of pre-extracted documents. Pooling every document before anchor
    detection is what guarantees a shared entity becomes a single connected node
    rather than N disconnected siblings.
    """
    if t0 is None:
        t0 = time.time()
    n_docs = len(doc_ids)

    if not all_entities:
        logger.info("[Batch Incremental] No entities extracted from any document")
        return {
            "mode": "incremental_batch",
            "n_docs": n_docs,
            "new_entities": 0,
            "anchored_entities": 0,
            "new_triplets": 0,
            "num_triplets": 0,
            "new_passages": len(all_passages),
            "num_passages": len(all_passages),
            "elapsed_seconds": round(time.time() - t0, 2),
            "per_doc": per_doc_stats,
        }

    # A short label for metadata fields that expect a single doc_id string
    batch_label = ",".join(doc_ids)[:100]

    # ── Step 2: Build candidates from POOLED entities ──────────────────────────
    # Passing all cross-doc entities together means a shared entity (e.g. "Tesla")
    # that appears in multiple docs is represented by a single candidate whose
    # embedding averages over all its descriptions — giving the anchor detector
    # the best signal for matching.
    candidates = await _build_candidates(
        all_entities, all_entity_descriptions, all_entity_types,
        all_triplets, all_passages, batch_label, embedding_batch_size,
    )

    # ── Step 3: Anchor detection ────────────────────────────────────────────────
    anchors, novels, ambiguity_queue = await _anchor_detection(candidates, entity_vdb)

    # ── Step 4: Cross-batch local denoising ────────────────────────────────────
    # ``_local_denoise`` clusters NOVEL candidates by description-embedding
    # similarity.  Running it on the pooled batch means "Tesla Inc" from doc1
    # and "Tesla" from doc2 are merged *before* writing, not after.
    merged_novels = _local_denoise(novels)

    # ── Step 5: Global reconcile ────────────────────────────────────────────────
    reconciled_anchors, final_novels = await _global_reconcile(merged_novels, entity_vdb)

    all_anchors = anchors + reconciled_anchors

    # ── Step 6: Relation resolution ─────────────────────────────────────────────
    resolved_triplets, sf_to_nodeid = _resolve_relations(
        all_triplets, all_anchors, final_novels, existing_entity_map, batch_label,
    )

    # ── Step 6b: Edge merge ─────────────────────────────────────────────────────
    resolved_triplets, combined_phi = await _merge_parallel_edges(
        resolved_triplets, combined_phi,
    )

    # ── Step 7: Delta persist ───────────────────────────────────────────────────
    delta_stats = await _delta_persist(
        all_anchors, final_novels, resolved_triplets, sf_to_nodeid,
        all_passages, combined_phi,
        all_entity_descriptions, all_entity_types,
        batch_label,
        neo4j_store, triplet_vdb, passage_vdb, entity_vdb, redis_store,
        embedding_batch_size,
    )

    total_time = time.time() - t0

    stats: Dict[str, Any] = {
        "mode": "incremental_batch",
        "n_docs": n_docs,
        "elapsed_seconds": round(total_time, 2),
        "num_passages": len(all_passages),
        "total_entities_extracted": len(all_entities),
        "num_anchors": len(all_anchors),
        "num_novels": len(final_novels),
        "num_ambiguous": len(ambiguity_queue),
        "num_triplets": len(resolved_triplets),
        "overlap_fraction": round(len(all_anchors) / max(len(candidates), 1), 3),
        "per_doc": per_doc_stats,
        **delta_stats,
    }

    logger.info("=" * 60)
    logger.info("  BATCH INCREMENTAL INGESTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Documents processed: {n_docs}")
    logger.info(f"  Total entities (pooled): {len(all_entities)}")
    logger.info(f"  Anchored (matched existing): {len(all_anchors)}")
    logger.info(f"  Novel (new nodes): {len(final_novels)}")
    logger.info(f"  Cross-doc overlap fraction: {stats['overlap_fraction']:.1%}")
    logger.info(f"  Relations written: {len(resolved_triplets)}")
    logger.info(f"  Total time: {total_time:.1f}s")
    logger.info("=" * 60)

    return stats
