"""
ingestion.pipeline — Full Ingestion Pipeline with Denoising
=============================================================
Four-stage pipeline: Extraction → Blocking → Matching → Merging.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter, defaultdict
from time import perf_counter as _perf
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from tqdm import tqdm

from models.schemas import (
    KnowledgeGraph, Passage, Triplet, TripleToPassageEntry, make_entity_id,
)
from .kg_construction import (
    chunk_document, extract_triplets_from_passage, _batch_embed,
)
from core.llm_bridge import (
    embed_texts_async, track_document, record_doc_graph_counts,
)
from core.config import get_kag_settings

logger = logging.getLogger("adt_KAG")


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 1: Chunking & KG Extraction
# ═══════════════════════════════════════════════════════════════════════════════

async def extract_raw_kg(
    documents: List[Dict[str, str]],
    max_token_size: int = 1200,
    overlap_token_size: int = 100,
    extraction_batch_size: int = 5,
) -> Tuple[List[Passage], List[Triplet], Dict[str, List[TripleToPassageEntry]], Set[str], Dict[str, str], Dict[str, str]]:
    """Stage 1: Chunk documents and extract entities with descriptions + relationships via LLM.

    Returns
    -------
    all_passages, unique_triplets, phi_index, entities, entity_descriptions, entity_types
    """
    from core.config import get_kag_settings
    from ingestion.table_extraction import process_document

    _cfg = get_kag_settings()
    _tables_on = bool(getattr(_cfg, "enable_table_extraction", True))
    _header_on = bool(getattr(_cfg, "prepend_doc_header", True))

    logger.info(f"[Stage 1] Chunking {len(documents)} documents...")
    narrative_passages: List[Passage] = []   # LLM OpenIE runs on these
    fact_passages: List[Passage] = []         # deterministic table rows (skip LLM)
    doc_ids: List[str] = []
    for doc in documents:
        doc_id = doc.get("id", hashlib.md5(doc["content"][:100].encode()).hexdigest()[:10])
        doc_ids.append(doc_id)
        content = doc["content"]

        header, doc_facts, doc_keys = "", [], []
        if _tables_on:
            try:
                header, doc_facts, doc_keys = process_document(doc_id, content)
            except Exception as exc:  # ingestion must never break on table parsing
                logger.warning(f"[Stage 1] table extraction failed for {doc_id}: {exc}")

        chunk_content = f"{header}\n\n{content}" if (_header_on and header) else content
        passages = chunk_document(
            content=chunk_content, doc_id=doc_id,
            max_token_size=max_token_size, overlap_token_size=overlap_token_size,
        )
        # Propagate stable document keys onto every narrative chunk so keyword /
        # dense retrieval can tie any section back to its document.
        for p in passages:
            p.doc_keys = list(doc_keys)
        narrative_passages.extend(passages)
        fact_passages.extend(doc_facts)

    all_passages: List[Passage] = narrative_passages + fact_passages
    logger.info(
        f"[Stage 1] Total passages: {len(all_passages)} "
        f"({len(narrative_passages)} narrative + {len(fact_passages)} table-fact)"
    )

    logger.info("[Stage 1] Extracting entities and relationships (LLM)...")
    all_entity_descriptions: Dict[str, str] = {}
    all_entity_types: Dict[str, str] = {}

    async def _extract_one(p: Passage):
        # track_document attributes every LLM/embedding call for this passage to
        # its source document, so the metrics report has a per-document breakdown.
        with track_document(p.doc_id):
            return await extract_triplets_from_passage(p)

    # Only narrative passages go through LLM OpenIE; fact passages already carry
    # deterministic triplets and must not be overwritten.
    #
    # Stream ALL passages through a single gather so the global LLM semaphore
    # (llm_max_concurrency) stays saturated — no per-batch barrier where fast
    # chunks wait for the slowest in their group. Set extraction_batch_size > 0
    # only to cap concurrent task creation for very large corpora.
    _batch = int(getattr(_cfg, "extraction_batch_size", 0) or 0)
    _extract_started = _perf()
    if _batch <= 0:
        _groups = [narrative_passages]
    else:
        _groups = [narrative_passages[i:i + _batch] for i in range(0, len(narrative_passages), _batch)]

    processed = 0
    for group in _groups:
        results = await asyncio.gather(
            *[_extract_one(p) for p in group],
            return_exceptions=True,
        )
        for passage, result in zip(group, results):
            if isinstance(result, Exception):
                logger.warning(f"Extraction error for {passage.passage_id}: {result}")
                continue
            triplets, ent_descs, ent_types = result
            passage.triplets = triplets
            for key, desc in ent_descs.items():
                existing = all_entity_descriptions.get(key, "")
                all_entity_descriptions[key] = f"{existing}<SEP>{desc}" if existing else desc
            all_entity_types.update(ent_types)
        processed += len(group)
        logger.info(f"  Processed passages {processed}/{len(narrative_passages)}")
    logger.info(
        "[Stage 1] LLM extraction over %d narrative passages took %.2fs",
        len(narrative_passages), _perf() - _extract_started,
    )

    _record_per_document_counts(all_passages, doc_ids)

    return assemble_raw_kg(all_passages, all_entity_descriptions, all_entity_types)


def _record_per_document_counts(all_passages: List[Passage], doc_ids: List[str]) -> None:
    """Record per-document extracted node (entity) / edge (triplet) counts.

    Counts are taken from each document's own passages *before* cross-document
    denoising, so they reflect what was extracted from that document specifically.
    """
    by_doc_entities: Dict[str, Set[str]] = defaultdict(set)
    by_doc_triplets: Dict[str, Set[str]] = defaultdict(set)
    for p in all_passages:
        for t in p.triplets:
            by_doc_triplets[p.doc_id].add(t.key)
            by_doc_entities[p.doc_id].add(t.head.lower().strip())
            by_doc_entities[p.doc_id].add(t.tail.lower().strip())
    for doc_id in doc_ids:
        record_doc_graph_counts(
            doc_id, len(by_doc_entities.get(doc_id, ())), len(by_doc_triplets.get(doc_id, ()))
        )


def assemble_raw_kg(
    all_passages: List[Passage],
    all_entity_descriptions: Dict[str, str],
    all_entity_types: Dict[str, str],
) -> Tuple[List[Passage], List[Triplet], Dict[str, List[TripleToPassageEntry]], Set[str], Dict[str, str], Dict[str, str]]:
    """Assemble the raw-KG tuple from passages that already carry triplets.

    Factored out of :func:`extract_raw_kg` so a pooled set of passages from
    multiple documents can run the *exact* same dedup / Φ / entity / backfill
    logic as a single-document extraction.
    """
    seen: Dict[str, int] = {}
    unique_triplets: List[Triplet] = []
    phi_index: Dict[str, List[TripleToPassageEntry]] = defaultdict(list)
    entities: Set[str] = set()

    for passage in all_passages:
        n_t = len(passage.triplets)
        if n_t == 0:
            continue
        weight = 1.0 / n_t
        for triplet in passage.triplets:
            rid = triplet.relation_id
            if triplet.key not in seen:
                seen[triplet.key] = len(unique_triplets)
                unique_triplets.append(triplet)
            phi_index[rid].append(
                TripleToPassageEntry(passage_id=passage.passage_id, weight=weight)
            )
            entities.add(triplet.head.lower().strip())
            entities.add(triplet.tail.lower().strip())

    # Backfill descriptions for entities that appear in triplets but have no
    # explicit LLM description (happens when LLM names differ slightly between
    # the entities array and the relationships array).
    _backfill_count = 0
    for ent in entities:
        if ent not in all_entity_descriptions:
            # Synthesize from the first triplet this entity participates in
            for t in unique_triplets:
                if t.head.lower().strip() == ent or t.tail.lower().strip() == ent:
                    all_entity_descriptions[ent] = (
                        t.description if t.description
                        else f"{t.head} {t.relation} {t.tail}"
                    )
                    _backfill_count += 1
                    break
    if _backfill_count:
        logger.info(f"[Stage 1] Backfilled descriptions for {_backfill_count} entities from triplet context")

    logger.info(f"[Stage 1] Raw KG: {len(entities)} entities, {len(unique_triplets)} unique triplets, {len(all_entity_descriptions)} with descriptions")
    return all_passages, unique_triplets, phi_index, entities, all_entity_descriptions, all_entity_types


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 2: Entity-Type Blocking
# ═══════════════════════════════════════════════════════════════════════════════

async def run_entity_type_blocking(
    entities: Set[str], triplets: List[Triplet],
    entity_descriptions: Optional[Dict[str, str]] = None,
    entity_types: Optional[Dict[str, str]] = None,
    max_cluster_size: int = 512, embedding_batch_size: int = 64,
) -> Tuple[Dict[int, List[str]], np.ndarray, List[str]]:
    """Group entities into clusters using entity_type blocking + description embeddings."""
    from .kmeans import KMeans

    _cfg = get_kag_settings()
    _km_n_init = max(1, int(getattr(_cfg, "kmeans_n_init", 3)))
    _km_max_iter = max(10, int(getattr(_cfg, "kmeans_max_iter", 100)))

    entity_relations: Dict[str, Set[str]] = defaultdict(set)
    entity_neighbors: Dict[str, Set[str]] = defaultdict(set)
    for t in triplets:
        h, r, tl = t.head.lower().strip(), t.relation, t.tail.lower().strip()
        entity_relations[h].add(r)
        entity_relations[tl].add(r)
        entity_neighbors[h].add(tl)
        entity_neighbors[tl].add(h)

    node_ids = sorted(entities)
    entity_descriptions = entity_descriptions or {}
    entity_types = entity_types or {}

    # Use descriptions for embedding (like adt_KAG); fall back to entity name
    texts = []
    for eid in node_ids:
        desc = entity_descriptions.get(eid, "")
        # Strip <SEP> for embedding — just use the first description or entity name
        if desc:
            first_desc = desc.split("<SEP>")[0].strip()
            texts.append(f"{eid}: {first_desc}")
        else:
            rels = ", ".join(sorted(entity_relations.get(eid, set()))[:10])
            neighs = ", ".join(sorted(entity_neighbors.get(eid, set()))[:10])
            texts.append(f"{eid} — relations: {rels} — neighbours: {neighs}")

    logger.info(f"[Stage 2] Embedding {len(node_ids)} entities for blocking...")
    embeddings = await _batch_embed(texts, embedding_batch_size)

    n_entities = len(node_ids)
    if n_entities < 6:
        cluster_to_nodes = {0: list(node_ids)}
        return cluster_to_nodes, embeddings, node_ids

    # Use entity_type for initial blocking if available
    has_types = any(entity_types.get(nid) for nid in node_ids)
    if has_types:
        entity_blocks: Dict[str, List[int]] = defaultdict(list)
        for idx, nid in enumerate(node_ids):
            etype = entity_types.get(nid, "unknown")
            entity_blocks[etype].append(idx)

        cluster_to_nodes: Dict[int, List[str]] = {}
        cid = 0
        for etype, indices in entity_blocks.items():
            if len(indices) <= max_cluster_size:
                cluster_to_nodes[cid] = [node_ids[i] for i in indices]
                cid += 1
            else:
                # Sub-split oversized type blocks via KMeans
                sub_k = max(2, int(np.sqrt(len(indices) / 10)))
                sub_km = KMeans(n_clusters=sub_k, random_state=42, n_init=_km_n_init, max_iter=_km_max_iter)
                sub_labels = sub_km.fit_predict(embeddings[indices])
                for sub_label in set(sub_labels):
                    members = [node_ids[indices[j]] for j in range(len(indices)) if sub_labels[j] == sub_label]
                    cluster_to_nodes[cid] = members
                    cid += 1
        logger.info(f"[Stage 2] {len(cluster_to_nodes)} clusters (entity_type blocking)")
    else:
        k = max(2, min(n_entities // 3, int(np.sqrt(n_entities / 5))))
        logger.info(f"[Stage 2] KMeans k={k} on {n_entities} entities (no entity types)...")
        km = KMeans(n_clusters=k, random_state=42, n_init=_km_n_init, max_iter=_km_max_iter)
        labels = km.fit_predict(embeddings)

        cluster_to_nodes: Dict[int, List[str]] = defaultdict(list)
        for idx, lbl in enumerate(labels):
            cluster_to_nodes[int(lbl)].append(node_ids[idx])

    # Sub-split oversized clusters
    new_cluster_id = max(cluster_to_nodes.keys()) + 1
    for cid in list(cluster_to_nodes.keys()):
        members = cluster_to_nodes[cid]
        if len(members) > max_cluster_size:
            indices = [node_ids.index(m) for m in members]
            sub_k = max(2, int(np.sqrt(len(members) / 10)))
            sub_km = KMeans(n_clusters=sub_k, random_state=42, n_init=_km_n_init, max_iter=_km_max_iter)
            sub_labels = sub_km.fit_predict(embeddings[indices])
            del cluster_to_nodes[cid]
            for i, idx in enumerate(indices):
                cluster_to_nodes[new_cluster_id + sub_labels[i]].append(node_ids[idx])
            new_cluster_id += sub_k

    logger.info(f"[Stage 2] {len(cluster_to_nodes)} clusters")
    return cluster_to_nodes, embeddings, node_ids


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 3: Ego + Neighbour Matching
# ═══════════════════════════════════════════════════════════════════════════════

def _build_adjacency_graph(entities: Set[str], triplets: List[Triplet]):
    adj: Dict[str, Set[str]] = defaultdict(set)
    for t in triplets:
        h, tl = t.head.lower().strip(), t.tail.lower().strip()
        adj[h].add(tl)
        adj[tl].add(h)
    return adj


def _avg_neighbor_embedding(entity, adj, id2emb, max_neighbors=10):
    dim = next(iter(id2emb.values())).shape[0] if id2emb else 768
    neighbors = list(adj.get(entity, set()))[:max_neighbors]
    if not neighbors:
        return np.zeros(dim, dtype=np.float32)
    embs = [id2emb[n] for n in neighbors if n in id2emb]
    return np.mean(embs, axis=0).astype(np.float32) if embs else np.zeros(dim, dtype=np.float32)


def run_ego_neighbor_matching(
    entities, triplets, cluster_to_nodes, node_ids, base_embeddings, *,
    max_neighbors=10, node_weight=0.7, neighbor_weight=0.3,
    similarity_threshold=0.95,
) -> List[Tuple[str, str, float]]:
    """Within each cluster, merge entity pairs above threshold."""
    adj = _build_adjacency_graph(entities, triplets)
    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    id2emb = {nid: base_embeddings[i] for i, nid in enumerate(node_ids)}

    logger.info("[Stage 3] Building ego + neighbour embeddings...")
    final_embs = np.zeros_like(base_embeddings)
    for i, nid in enumerate(tqdm(node_ids, desc="Pooling", leave=False)):
        neigh_emb = _avg_neighbor_embedding(nid, adj, id2emb, max_neighbors)
        final_embs[i] = node_weight * base_embeddings[i] + neighbor_weight * neigh_emb

    # Normalize once for cosine similarity via dot product
    _norms = np.linalg.norm(final_embs, axis=1, keepdims=True)
    final_embs_normed = final_embs / np.where(_norms < 1e-10, 1.0, _norms)

    logger.info("[Stage 3] Computing intra-cluster similarity...")
    all_pairs: List[Tuple[str, str, float]] = []
    for _cid, members in tqdm(cluster_to_nodes.items(), desc="Clusters", leave=False):
        indexed = [(nid, id_to_idx[nid]) for nid in members if nid in id_to_idx]
        if len(indexed) < 2:
            continue
        ids = [nid for nid, _ in indexed]
        indices = [idx for _, idx in indexed]
        cluster_embs = final_embs_normed[indices]
        sim_matrix = cluster_embs @ cluster_embs.T
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                if sim_matrix[i, j] >= similarity_threshold:
                    all_pairs.append((ids[i], ids[j], float(sim_matrix[i, j])))

    all_pairs.sort(key=lambda x: x[2], reverse=True)

    parent: Dict[str, str] = {}

    def _find(v):
        if v not in parent:
            parent[v] = v
        if v == parent[v]:
            return v
        parent[v] = _find(parent[v])
        return parent[v]

    merged = 0
    merge_pairs: List[Tuple[str, str, float]] = []
    for a, b, sim in all_pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra > rb:
                ra, rb = rb, ra
            parent[rb] = ra
            merge_pairs.append((a, b, round(sim, 4)))
            merged += 1

    logger.info(f"[Stage 3] threshold={similarity_threshold}, merged={merged}/{len(entities)} entities")
    return merge_pairs


# ═══════════════════════════════════════════════════════════════════════════════
#  Stage 4: Direct Merging
# ═══════════════════════════════════════════════════════════════════════════════

def run_direct_merge(entities, triplets, phi_index, merge_pairs):
    """Apply entity merges: retarget endpoints, remove self-loops, dedup."""
    if not merge_pairs:
        logger.info("[Stage 4] No merges to apply")
        return entities, triplets, phi_index

    parent: Dict[str, str] = {}

    def _find(v):
        if v not in parent:
            parent[v] = v
        if v == parent[v]:
            return v
        parent[v] = _find(parent[v])
        return parent[v]

    for a, b, _ in merge_pairs:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra > rb:
                ra, rb = rb, ra
            parent[rb] = ra

    canonical = {ent: _find(ent) for ent in entities}

    new_triplets = []
    seen_keys: Set[str] = set()
    removed_selfloops = 0
    removed_dupes = 0

    for t in triplets:
        h = canonical.get(t.head.lower().strip(), t.head.lower().strip())
        tl = canonical.get(t.tail.lower().strip(), t.tail.lower().strip())
        new_t = Triplet(head=h, relation=t.relation, tail=tl, description=t.description, keywords=t.keywords)

        if new_t.head == new_t.tail:
            removed_selfloops += 1
            continue
        if new_t.key in seen_keys:
            removed_dupes += 1
            old_rid = t.relation_id
            new_rid = new_t.relation_id
            if old_rid in phi_index and old_rid != new_rid:
                phi_index.setdefault(new_rid, []).extend(phi_index.pop(old_rid, []))
            continue

        seen_keys.add(new_t.key)
        new_triplets.append(new_t)

        old_rid = t.relation_id
        new_rid = new_t.relation_id
        if old_rid != new_rid and old_rid in phi_index:
            entries = phi_index.pop(old_rid)
            phi_index.setdefault(new_rid, []).extend(entries)

    new_entities = set()
    for t in new_triplets:
        new_entities.add(t.head.lower().strip())
        new_entities.add(t.tail.lower().strip())

    logger.info(
        f"[Stage 4] Merged {len(entities) - len(new_entities)} entities, "
        f"{len(triplets)} → {len(new_triplets)} triplets"
    )
    return new_entities, new_triplets, phi_index


# ═══════════════════════════════════════════════════════════════════════════════
#  Full Ingestion Pipeline
# ═══════════════════════════════════════════════════════════════════════════════

async def run_ingestion_pipeline(
    documents: List[Dict[str, str]], *,
    max_token_size: int = 1200, overlap_token_size: int = 100,
    embedding_batch_size: int = 64, similarity_threshold: float = 0.95,
    enable_denoising: bool = True,
) -> KnowledgeGraph:
    """End-to-end ingestion: extraction → denoising → final KG.

    Thin wrapper: Stage 1 extraction, then the global denoise+build half
    (:func:`run_denoise_and_build`).
    """
    all_passages, raw_triplets, phi_index, raw_entities, entity_descriptions, entity_types = await extract_raw_kg(
        documents, max_token_size=max_token_size,
        overlap_token_size=overlap_token_size,
    )
    return await run_denoise_and_build(
        all_passages, raw_triplets, phi_index, raw_entities,
        entity_descriptions, entity_types,
        embedding_batch_size=embedding_batch_size,
        similarity_threshold=similarity_threshold,
        enable_denoising=enable_denoising,
    )


async def run_denoise_and_build(
    all_passages: List[Passage],
    triplets: List[Triplet],
    phi_index: Dict[str, List[TripleToPassageEntry]],
    entities: Set[str],
    entity_descriptions: Dict[str, str],
    entity_types: Dict[str, str],
    *,
    embedding_batch_size: int = 64,
    similarity_threshold: float = 0.95,
    enable_denoising: bool = True,
) -> KnowledgeGraph:
    """Stages 2-4 + edge-merge + KG build on a *globally pooled* extraction.

    This is the global build half of ingestion. It must receive the entity set
    pooled across the entire batch so that cross-document entity denoising
    operates on the full corpus.
    """
    # ── Separate deterministic table-fact triplets from narrative triplets ──
    # Fact triplets carry canonical accident-id → literal-value pairs; they must
    # NOT be embedded/blocked/matched/LLM-merged (wasted work + risk of merging
    # distinct literal values). They are unioned back in just before KG build.
    fact_triplet_keys: Set[str] = set()
    for _p in all_passages:
        if getattr(_p, "is_fact", False):
            for _t in _p.triplets:
                fact_triplet_keys.add(_t.key)

    fact_triplets: List[Triplet] = []
    narrative_triplets: List[Triplet] = []
    for _t in triplets:
        (fact_triplets if _t.key in fact_triplet_keys else narrative_triplets).append(_t)

    if fact_triplets:
        narrative_entity_set: Set[str] = set()
        for _t in narrative_triplets:
            narrative_entity_set.add(_t.head.lower().strip())
            narrative_entity_set.add(_t.tail.lower().strip())
        # Preserve Φ entries belonging to fact triplets (keyed by relation_id).
        fact_phi = {t.relation_id: phi_index[t.relation_id]
                    for t in fact_triplets if t.relation_id in phi_index}
        # Denoise/edge-merge operate on the narrative subset only.
        triplets = narrative_triplets
        entities = entities & narrative_entity_set
        phi_index = {rid: e for rid, e in phi_index.items() if rid not in fact_phi}
        logger.info(
            "[Denoise] bypassing %d deterministic table-fact triplets "
            "(denoising %d narrative entities)", len(fact_triplets), len(entities),
        )
    else:
        fact_phi = {}

    if enable_denoising and len(entities) >= 10:
        logger.info("=" * 60)
        logger.info("  DENOISING PIPELINE")
        logger.info("=" * 60)

        cluster_to_nodes, entity_embeddings, node_ids = await run_entity_type_blocking(
            entities, triplets,
            entity_descriptions=entity_descriptions,
            entity_types=entity_types,
            embedding_batch_size=embedding_batch_size,
        )
        merge_pairs = run_ego_neighbor_matching(
            entities, triplets, cluster_to_nodes, node_ids, entity_embeddings,
            similarity_threshold=similarity_threshold,
        )

        max_merge_ratio = 0.30
        max_merges = int(len(entities) * max_merge_ratio)
        if len(merge_pairs) > max_merges:
            merge_pairs = sorted(merge_pairs, key=lambda x: x[2], reverse=True)[:max_merges]

        entities, triplets, phi_index = run_direct_merge(
            entities, triplets, phi_index, merge_pairs,
        )

        logger.info("  DENOISING COMPLETE")
    elif not enable_denoising:
        logger.info("[Denoising] Skipped (disabled)")
    else:
        logger.info("[Denoising] Skipped (too few entities)")

    # ── Edge merge: ONE relation per (src, tgt) pair via LLM summarization ──
    logger.info("[Edge Merge] Ensuring one relation per (src, tgt) pair...")
    edge_map: Dict[Tuple[str, str], List[int]] = {}
    for i, t in enumerate(triplets):
        pair = (t.head.lower().strip(), t.tail.lower().strip())
        edge_map.setdefault(pair, []).append(i)

    multi_edge_pairs = [(p, idxs) for p, idxs in edge_map.items() if len(idxs) > 1]
    logger.info(
        f"[Edge Merge] {len(edge_map)} unique (src,tgt) pairs — "
        f"{len(multi_edge_pairs)} need merging ({len(triplets) - len(edge_map)} duplicate edges)"
    )

    merged_triplets = []
    merged_phi = {}
    edges_to_summarize = []

    # Edge-merge mode: "smart" calls the LLM only when a (head,tail) pair has
    # genuinely DIFFERENT relations to reconcile; "heuristic" never calls the
    # LLM (deterministic pick); "llm" is the legacy always-summarize behaviour.
    _merge_mode = str(getattr(get_kag_settings(), "adt_kag_edge_merge_mode", "smart")).lower()

    def _deterministic_merge(first, indices):
        """Merge duplicate/near-duplicate relations without an LLM call: keep the
        most frequent relation (tie-break shortest), pool descriptions/keywords/Φ."""
        rel_counts: Counter = Counter()
        combined_phi: list = []
        descs: list = []
        kws: list = []
        for idx in indices:
            tri = triplets[idx]
            rel_counts[tri.relation.strip()] += 1
            if tri.relation_id in phi_index:
                combined_phi.extend(phi_index[tri.relation_id])
            if tri.description:
                descs.append(tri.description)
            if tri.keywords:
                kws.append(tri.keywords)
        best_rel = sorted(rel_counts.items(), key=lambda kv: (-kv[1], len(kv[0])))[0][0]
        desc = "; ".join(dict.fromkeys(descs)) if descs else f"{first.head} {best_rel} {first.tail}"
        keywords = ", ".join(sorted(set(kws))) if kws else ""
        return Triplet(head=first.head, relation=best_rel, tail=first.tail,
                       description=desc, keywords=keywords), combined_phi

    for (_h, _t), indices in edge_map.items():
        first = triplets[indices[0]]
        if len(indices) == 1:
            merged_triplets.append(first)
            rid = first.relation_id
            if rid in phi_index:
                merged_phi[rid] = phi_index[rid]
            continue

        unique_rels = {triplets[idx].relation.strip().lower() for idx in indices}
        if _merge_mode == "llm":
            needs_llm = True
        elif _merge_mode == "heuristic":
            needs_llm = False
        else:  # "smart": only reconcile via LLM when relations actually conflict
            needs_llm = len(unique_rels) > 1

        if not needs_llm:
            merged_t, combined_phi_entries = _deterministic_merge(first, indices)
            merged_triplets.append(merged_t)
            if combined_phi_entries:
                merged_phi[merged_t.relation_id] = combined_phi_entries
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
        edges_to_summarize.append((first.head, first.tail, ordered_rels, first, combined_phi_entries, all_descs, all_kws))

    if edges_to_summarize:
        import json as _json
        from core.llm_bridge import llm_complete
        from core.prompts import RELATION_SUMMARIZE_PROMPT

        for batch_start in range(0, len(edges_to_summarize), 10):
            batch = edges_to_summarize[batch_start : batch_start + 10]
            tasks = []
            for head, tail, rels, _first, _phi, _descs, _kws in batch:
                prompt = RELATION_SUMMARIZE_PROMPT.format(
                    head=head, tail=tail, relations=", ".join(rels)
                )
                tasks.append(llm_complete(prompt=prompt))
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for (head, tail, rels, first, combined_phi_entries, descs, kws_list), result in zip(batch, results):
                merged_rel = rels[0]
                merged_desc_llm = ""
                if not isinstance(result, Exception):
                    raw = result.strip()
                    # Strip markdown code fences if present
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
                merged_desc = merged_desc_llm if merged_desc_llm else ("; ".join(descs) if descs else f"{first.head} {merged_rel} {first.tail}")
                merged_kws = ", ".join(sorted(set(kws_list))) if kws_list else ""
                merged_t = Triplet(head=first.head, relation=merged_rel, tail=first.tail, description=merged_desc, keywords=merged_kws)
                merged_triplets.append(merged_t)
                if combined_phi_entries:
                    merged_phi[merged_t.relation_id] = combined_phi_entries
                logger.info(
                    f"  [Merged] ({first.head}, {first.tail}): "
                    f"[{', '.join(rels)}] → [{merged_rel}]"
                )

    logger.info(
        f"[Edge Merge] Done: {len(triplets)} → {len(merged_triplets)} triplets "
        f"({len(edges_to_summarize)} pairs merged)"
    )
    triplets = merged_triplets
    phi_index = merged_phi

    # ── Union deterministic table facts back in (they bypassed denoise/merge) ──
    if fact_triplets:
        existing_keys = {t.key for t in triplets}
        for t in fact_triplets:
            if t.key not in existing_keys:
                triplets.append(t)
                existing_keys.add(t.key)
        for rid, entries in fact_phi.items():
            phi_index.setdefault(rid, entries)
        for t in fact_triplets:
            entities.add(t.head.lower().strip())
            entities.add(t.tail.lower().strip())
        logger.info("[Build KG] Re-attached %d table-fact triplets", len(fact_triplets))

    surviving_entities = set()
    for t in triplets:
        surviving_entities.add(t.head.lower().strip())
        surviving_entities.add(t.tail.lower().strip())
    entities = entities & surviving_entities

    # ── Build final KnowledgeGraph ────────────────────────────────
    logger.info("[Build KG] Assembling final KnowledgeGraph...")
    kg = KnowledgeGraph()
    kg.entities = entities
    kg.entity_descriptions = {k: v for k, v in entity_descriptions.items() if k in entities}
    kg.entity_types = {k: v for k, v in entity_types.items() if k in entities}

    # Build entity_name → node_id mapping (used as MERGE key in Neo4j)
    for ent in entities:
        desc = kg.entity_descriptions.get(ent, "")
        etype = kg.entity_types.get(ent, "")
        kg.entity_name_to_id[ent] = make_entity_id(ent, desc, entity_type=etype)

    seen_rids: Dict[str, int] = {}
    for t in triplets:
        idx = len(kg.triplets)
        rid = t.relation_id
        seen_rids[rid] = idx
        kg.triplets.append(t)
        kg.relation_id_to_index[rid] = idx

    # Assign head_id / tail_id to all triplets using entity_name_to_id
    for t in kg.triplets:
        t.head_id = kg.entity_name_to_id.get(t.head.lower().strip(), make_entity_id(t.head.lower().strip()))
        t.tail_id = kg.entity_name_to_id.get(t.tail.lower().strip(), make_entity_id(t.tail.lower().strip()))

    for rid, entries in phi_index.items():
        if rid in seen_rids:
            kg.triple_to_passage_index[rid] = entries

    for passage in all_passages:
        kg.passages[passage.passage_id] = passage
        kg.passage_contents.append(passage.content)
        kg.passage_ids.append(passage.passage_id)

    for idx, t in enumerate(kg.triplets):
        kg.adjacency[t.head.lower().strip()].add(idx)
        kg.adjacency[t.tail.lower().strip()].add(idx)

    logger.info("[Build KG] Embedding triplets (with descriptions)...")
    _embed_started = _perf()
    if kg.triplets:
        triplet_texts = [t.serialize_rich() for t in kg.triplets]
        kg.triplet_embeddings = await _batch_embed(triplet_texts, embedding_batch_size)
        norms = np.linalg.norm(kg.triplet_embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        kg.triplet_embeddings = kg.triplet_embeddings / norms

    logger.info("[Build KG] Embedding passages...")
    if kg.passage_contents:
        kg.passage_embeddings = await _batch_embed(kg.passage_contents, embedding_batch_size)
        norms = np.linalg.norm(kg.passage_embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        kg.passage_embeddings = kg.passage_embeddings / norms
    logger.info(
        "[Build KG] Embedded %d triplets + %d passages in %.2fs",
        len(kg.triplets), len(kg.passage_contents), _perf() - _embed_started,
    )

    logger.info(
        f"[Build KG] Final KG: {len(kg.entities)} entities, "
        f"{len(kg.triplets)} triplets, {len(kg.passages)} passages"
    )

    # ── Ingestion Summary ─────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("  INGESTION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"  Entities: {len(kg.entities)}")
    for ent in sorted(kg.entities)[:20]:
        desc = kg.entity_descriptions.get(ent, "")
        short_desc = (desc.split("<SEP>")[0][:80] + "...") if len(desc.split("<SEP>")[0]) > 80 else desc.split("<SEP>")[0]
        logger.info(f"    {ent} | {short_desc}")
    if len(kg.entities) > 20:
        logger.info(f"    ... and {len(kg.entities) - 20} more entities")
    logger.info(f"  Relations: {len(kg.triplets)}")
    for t in kg.triplets[:20]:
        short_desc = (t.description[:80] + "...") if len(t.description) > 80 else t.description
        logger.info(f"    {t.head} -[{t.relation}]-> {t.tail} | {short_desc}")
    if len(kg.triplets) > 20:
        logger.info(f"    ... and {len(kg.triplets) - 20} more relations")
    logger.info("=" * 60)

    return kg
