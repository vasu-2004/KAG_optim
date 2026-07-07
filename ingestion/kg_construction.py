"""
ingestion.kg_construction — Phase I: Knowledge Graph Construction
==================================================================
Chunking, OpenIE extraction, KG building, and persistent store push/load.
Adapted from core/kg_construction.py with imports from models.schemas.
"""
from __future__ import annotations

import asyncio
import json
import logging
import hashlib
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import tiktoken

from models.schemas import (
    KnowledgeGraph, Passage, Triplet, TripleToPassageEntry, make_entity_id,
)
from core.llm_bridge import (
    llm_complete, embed_texts_async, get_entity_extraction_model,
)
from core.prompts import ENTITY_EXTRACTION_PROMPT, ENTITY_GLEANING_PROMPT
from core.config import get_kag_settings

logger = logging.getLogger("adt_KAG")


def _get_max_gleaning_rounds() -> int:
    """Max gleaning rounds for triplet extraction (re-prompt for missed items)."""
    try:
        return max(0, min(int(get_kag_settings().entity_extraction_max_gleaning), 10))
    except (TypeError, ValueError):
        return 3


# ═══════════════════════════════════════════════════════════════════════════════
#  Chunking
# ═══════════════════════════════════════════════════════════════════════════════

_ENCODER = None


def _get_encoder(model_name: str = "gpt-4o-mini"):
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = tiktoken.encoding_for_model(model_name)
    return _ENCODER


def chunk_document(
    content: str,
    doc_id: str = "doc_0",
    max_token_size: int = 1200,
    overlap_token_size: int = 100,
) -> List[Passage]:
    """Partition a document into overlapping passages."""
    encoder = _get_encoder()
    tokens = encoder.encode(content)
    passages = []

    step = max(1, max_token_size - overlap_token_size)
    for idx, start in enumerate(range(0, len(tokens), step)):
        chunk_tokens = tokens[start : start + max_token_size]
        chunk_text = encoder.decode(chunk_tokens).strip()
        if not chunk_text:
            continue

        passage_id = hashlib.md5(f"{doc_id}_{idx}_{chunk_text[:100]}".encode()).hexdigest()[:16]
        passages.append(Passage(
            passage_id=passage_id,
            content=chunk_text,
            doc_id=doc_id,
            chunk_index=idx,
        ))

    logger.info(f"Chunked document '{doc_id}' into {len(passages)} passages")
    return passages


# ═══════════════════════════════════════════════════════════════════════════════
#  OpenIE Triplet Extraction (LLM-based)
# ═══════════════════════════════════════════════════════════════════════════════

async def extract_triplets_from_passage(passage: Passage) -> Tuple[List[Triplet], Dict[str, str], Dict[str, str]]:
    """Use LLM to extract entities with descriptions and relationships from a passage.

    Returns
    -------
    triplets : list of Triplet
    entity_descriptions : dict mapping lowercased entity name → description
    entity_types : dict mapping lowercased entity name → entity type
    """
    prompt = ENTITY_EXTRACTION_PROMPT.format(text=passage.content)
    extraction_model = get_entity_extraction_model()

    _BAD_ENTITIES = {
        "he", "she", "it", "they", "him", "her", "them", "his", "its",
        "their", "who", "which", "that", "this", "these", "those",
        "someone", "something", "everyone", "everything", "anyone",
        "the team", "the group", "the hero", "the villain", "the person",
        "i", "me", "my", "we", "us", "our", "you", "your",
    }

    def _parse_extracted_data(data: dict) -> Tuple[List[Triplet], Dict[str, str], Dict[str, str]]:
        entity_descriptions: Dict[str, str] = {}
        entity_types: Dict[str, str] = {}
        triplets: List[Triplet] = []
        for ent in data.get("entities", []):
            if not isinstance(ent, dict):
                continue
            name = str(ent.get("name", "")).strip()
            if not name or len(name) < 2:
                continue
            if name.lower() in _BAD_ENTITIES:
                continue
            etype = str(ent.get("type", "category")).strip().lower()
            desc = str(ent.get("description", "")).strip()
            key = name.lower().strip()
            if desc:
                existing = entity_descriptions.get(key, "")
                entity_descriptions[key] = f"{existing}<SEP>{desc}" if existing else desc
            entity_types[key] = etype
        for rel in data.get("relationships", []):
            if not isinstance(rel, dict):
                continue
            src = str(rel.get("source", "")).strip()
            tgt = str(rel.get("target", "")).strip()
            relation = str(rel.get("relation", "")).strip()
            if not src or not tgt or not relation:
                continue
            if src.lower() in _BAD_ENTITIES or tgt.lower() in _BAD_ENTITIES:
                continue
            if len(src) < 2 or len(tgt) < 2:
                continue
            desc = str(rel.get("description", "")).strip()
            keywords = str(rel.get("keywords", "")).strip()
            triplets.append(Triplet(
                head=src, relation=relation, tail=tgt,
                description=desc, keywords=keywords,
            ))
        return triplets, entity_descriptions, entity_types

    # ── Initial extraction (with up to max_attempts retries) ──────────────────
    triplets: List[Triplet] = []
    entity_descriptions: Dict[str, str] = {}
    entity_types: Dict[str, str] = {}
    got_result = False
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            # On retry, use a more aggressive system prompt to get relationships
            if attempt == 1:
                sys_prompt = (
                    "You are a knowledge graph extraction engine. Output ONLY valid JSON. "
                    "Keep entity descriptions SHORT (under 15 words each). "
                    "The relationships array is the MOST IMPORTANT part — never omit it."
                )
            else:
                sys_prompt = (
                    "You are a knowledge graph extraction engine. Output ONLY valid JSON. "
                    "CRITICAL: You MUST include BOTH entities AND relationships arrays. "
                    "Keep ALL descriptions under 10 words. Limit to 20 entities max. "
                    "Every entity MUST appear in at least one relationship. "
                    "Output relationships IMMEDIATELY after entities — do NOT run out of space."
                )
            response = await llm_complete(
                prompt=prompt,
                system_prompt=sys_prompt,
                model_name=extraction_model,
            )
            data = _parse_extraction_json(response)
            triplets, entity_descriptions, entity_types = _parse_extracted_data(data)

            # Retry if: (a) nothing extracted at all, or
            # (b) entities found but zero relationships (likely truncated LLM output)
            if not entity_descriptions and not triplets:
                if attempt < max_attempts:
                    logger.warning(
                        f"Empty extraction on attempt {attempt}/{max_attempts} for "
                        f"passage {passage.passage_id} — retrying..."
                    )
                    continue
                logger.warning(
                    f"Empty extraction after {max_attempts} attempts for passage {passage.passage_id}"
                )
            elif entity_descriptions and not triplets:
                if attempt < max_attempts:
                    logger.warning(
                        f"Found {len(entity_descriptions)} entities but 0 relationships on attempt "
                        f"{attempt}/{max_attempts} for passage {passage.passage_id} "
                        f"(likely truncated output) — retrying..."
                    )
                    continue
                logger.warning(
                    f"Found entities but no relationships after {max_attempts} attempts "
                    f"for passage {passage.passage_id}"
                )

            got_result = True
            break

        except Exception as exc:
            if attempt < max_attempts:
                logger.warning(
                    f"Extraction attempt {attempt}/{max_attempts} failed for "
                    f"passage {passage.passage_id}: {exc} — retrying..."
                )
            else:
                logger.warning(f"Extraction failed for passage {passage.passage_id}: {exc}")

    if not got_result and not (entity_descriptions or triplets):
        return [], {}, {}

    # ── Gleaning rounds — recover entities/relations missed by the first pass ──
    max_gleaning = _get_max_gleaning_rounds()
    # Adaptive gleaning: when the first pass is already dense, skip the extra
    # (sequential, expensive) gleaning rounds. Bounded by max_gleaning otherwise.
    try:
        _s = get_kag_settings()
        if getattr(_s, "adaptive_gleaning", True):
            _min_ents = int(getattr(_s, "adaptive_gleaning_min_entities", 8))
            if len(entity_descriptions) >= _min_ents and len(triplets) >= max(1, _min_ents - 1):
                logger.debug(
                    "[Adaptive gleaning] passage %s already dense (%d entities, %d relations) — skipping gleaning",
                    passage.passage_id, len(entity_descriptions), len(triplets),
                )
                max_gleaning = 0
    except Exception:
        pass
    if max_gleaning > 0 and (entity_descriptions or triplets):
        seen_triplet_keys: Set[str] = {t.key for t in triplets}
        glean_sys_prompt = (
            "You are a knowledge graph extraction engine performing a GLEANING pass. "
            "Output ONLY valid JSON containing entities/relationships that were MISSED "
            "previously. Do not repeat already-extracted items. Same rules as before."
        )
        for round_num in range(1, max_gleaning + 1):
            known_entity_names = set(entity_descriptions.keys())
            for t in triplets:
                known_entity_names.add(t.head.lower().strip())
                known_entity_names.add(t.tail.lower().strip())
            known_entities = ", ".join(sorted(known_entity_names))[:2000]
            known_relationships = "; ".join(
                f"{t.head} -> {t.relation} -> {t.tail}" for t in triplets
            )[:3000]
            glean_prompt = ENTITY_GLEANING_PROMPT.format(
                text=passage.content,
                known_entities=known_entities or "(none)",
                known_relationships=known_relationships or "(none)",
            )
            try:
                glean_resp = await llm_complete(
                    prompt=glean_prompt,
                    system_prompt=glean_sys_prompt,
                    model_name=extraction_model,
                )
                g_triplets, g_descs, g_types = _parse_extracted_data(
                    _parse_extraction_json(glean_resp)
                )
            except Exception as exc:
                logger.warning(
                    f"Gleaning round {round_num}/{max_gleaning} failed for "
                    f"passage {passage.passage_id}: {exc}"
                )
                break

            new_items = 0
            for key, desc in g_descs.items():
                if key not in entity_descriptions:
                    entity_descriptions[key] = desc
                    new_items += 1
                elif desc:
                    entity_descriptions[key] = f"{entity_descriptions[key]}<SEP>{desc}"
            for key, etype in g_types.items():
                entity_types.setdefault(key, etype)
            for t in g_triplets:
                if t.key not in seen_triplet_keys:
                    seen_triplet_keys.add(t.key)
                    triplets.append(t)
                    new_items += 1

            logger.debug(
                f"[Gleaning {round_num}/{max_gleaning}] passage {passage.passage_id}: "
                f"+{new_items} new items (model={extraction_model})"
            )
            if new_items == 0:
                break

    logger.debug(
        f"Extracted {len(entity_descriptions)} entities, {len(triplets)} relationships "
        f"from passage {passage.passage_id} (model={extraction_model}, "
        f"gleaning≤{max_gleaning})"
    )
    return triplets, entity_descriptions, entity_types


def _extract_complete_json_objects(text: str) -> List[dict]:
    """Use bracket-tracking to extract all syntactically complete JSON objects from text."""
    objects: List[dict] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] != '{':
            i += 1
            continue
        depth = 0
        in_string = False
        escape_next = False
        start = i
        j = i
        while j < n:
            ch = text[j]
            if escape_next:
                escape_next = False
                j += 1
                continue
            if ch == '\\' and in_string:
                escape_next = True
                j += 1
                continue
            if ch == '"':
                in_string = not in_string
            elif not in_string:
                if ch == '{':
                    depth += 1
                elif ch == '}':
                    depth -= 1
                    if depth == 0:
                        try:
                            obj = json.loads(text[start:j + 1])
                            if isinstance(obj, dict):
                                objects.append(obj)
                        except json.JSONDecodeError:
                            pass
                        i = j
                        break
            j += 1
        i += 1
    return objects


def _parse_extraction_json(text: str) -> dict:
    """Extract JSON object from LLM response text, with partial recovery for truncated responses."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"```\s*$", "", text)
        text = text.strip()

    # 1. Full parse
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass

    # 2. Find outermost JSON object (greedy)
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        try:
            result = json.loads(match.group())
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            pass

    # 2b. Truncated JSON repair: try to close arrays and object for truncated LLM output
    brace_start = text.find("{")
    if brace_start >= 0:
        fragment = text[brace_start:]
        # Try progressively aggressive repairs
        for suffix in ["]}", "\"]}}", "\"}]}", "\"]}]}", "\"}]}}"]:
            try:
                result = json.loads(fragment + suffix)
                if isinstance(result, dict):
                    logger.info(
                        "Repaired truncated JSON with suffix %r — entities=%d, relationships=%d",
                        suffix,
                        len(result.get("entities", [])),
                        len(result.get("relationships", [])),
                    )
                    return result
            except json.JSONDecodeError:
                continue

    # 3. Fallback: old-style array of triplets
    match = re.search(r"\[[\s\S]*\]", text)
    if match:
        try:
            arr = json.loads(match.group())
            if isinstance(arr, list):
                relationships = []
                for item in arr:
                    if isinstance(item, (list, tuple)) and len(item) >= 3:
                        relationships.append({
                            "source": str(item[0]),
                            "target": str(item[2]),
                            "relation": str(item[1]),
                        })
                return {"entities": [], "relationships": relationships}
        except json.JSONDecodeError:
            pass

    # 4. Partial recovery
    all_objects = _extract_complete_json_objects(text)
    entities = [o for o in all_objects if "name" in o and "type" in o]
    relationships = [o for o in all_objects if "source" in o and "target" in o and "relation" in o]
    if entities or relationships:
        logger.warning(
            f"Partial JSON recovery: recovered {len(entities)} entities, "
            f"{len(relationships)} relationships from truncated response"
        )
        return {"entities": entities, "relationships": relationships}

    logger.warning(f"Failed to parse extraction JSON: {text[:200]}")
    return {"entities": [], "relationships": []}


# ═══════════════════════════════════════════════════════════════════════════════
#  Batch Embedding Helper
# ═══════════════════════════════════════════════════════════════════════════════

async def _batch_embed(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """Embed texts in batches to avoid API limits."""
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embeddings = await embed_texts_async(batch)
        all_embeddings.append(embeddings)
    return np.concatenate(all_embeddings, axis=0)

# ═══════════════════════════════════════════════════════════════════════════════
#  Persistent Storage Push/Load
# ═══════════════════════════════════════════════════════════════════════════════

async def push_kg_to_persistent_stores(kg, neo4j_store, triplet_vdb, passage_vdb, redis_store,
                                       opensearch_store=None):
    """Push the in-memory KnowledgeGraph to all persistent stores.

    Clears old data first to prevent stale/orphaned entries that cause
    count mismatches between Neo4j, pgvector, and Redis.

    ``opensearch_store`` (optional) receives a BM25 copy of every passage for the
    lexical retrieval arm; when None or unavailable it is simply skipped.
    """
    logger.info("Clearing old data before push (Neo4j + pgvector + Redis)...")

    try:
        await neo4j_store.clear_graph()
    except Exception as e:
        logger.warning(f"Neo4j clear failed (continuing): {e}")
    try:
        await triplet_vdb.truncate()
    except Exception as e:
        logger.warning(f"Triplet VDB truncate failed (continuing): {e}")
    try:
        await passage_vdb.truncate()
    except Exception as e:
        logger.warning(f"Passage VDB truncate failed (continuing): {e}")
    try:
        redis_store.flush()
    except Exception as e:
        logger.warning(f"Redis flush failed (continuing): {e}")
    if opensearch_store is not None:
        try:
            opensearch_store.clear()
        except Exception as e:
            logger.warning(f"OpenSearch clear failed (continuing): {e}")

    logger.info("Pushing KG to persistent stores (Neo4j + pgvector + Redis)...")

    neo4j_store.push_entities_and_triplets(
        kg.entities, kg.triplets,
        entity_descriptions=kg.entity_descriptions,
        entity_types=kg.entity_types,
        entity_name_to_id=kg.entity_name_to_id,
    )

    if kg.triplet_embeddings is not None and len(kg.triplets) > 0:
        triplet_ids = [hashlib.md5(t.relation_id.encode()).hexdigest()[:16] for t in kg.triplets]
        triplet_contents = [t.serialize() for t in kg.triplets]
        triplet_meta = [
            {"head": t.head, "relation": t.relation, "tail": t.tail,
             "relation_id": t.relation_id,
             "head_id": t.head_id or kg.entity_name_to_id.get(t.head.lower().strip(), ""),
             "tail_id": t.tail_id or kg.entity_name_to_id.get(t.tail.lower().strip(), ""),
             }
            for t in kg.triplets
        ]
        await triplet_vdb.upsert_embeddings(
            ids=triplet_ids, contents=triplet_contents,
            embeddings=kg.triplet_embeddings, metadata_list=triplet_meta,
        )

    if kg.passage_embeddings is not None and len(kg.passage_ids) > 0:
        passage_meta = []
        for pid in kg.passage_ids:
            p = kg.passages.get(pid)
            passage_meta.append({
                "doc_id": p.doc_id if p else "",
                "chunk_index": p.chunk_index if p else 0,
                "section": getattr(p, "section", "narrative") if p else "narrative",
                "doc_keys": getattr(p, "doc_keys", []) if p else [],
            })
        await passage_vdb.upsert_embeddings(
            ids=kg.passage_ids, contents=kg.passage_contents,
            embeddings=kg.passage_embeddings, metadata_list=passage_meta,
        )

    # Lexical (BM25) index — optional; no-op if OpenSearch is unavailable.
    if opensearch_store is not None:
        try:
            os_docs = [
                {
                    "passage_id": pid,
                    "content": (kg.passages[pid].content if pid in kg.passages else ""),
                    "doc_id": (kg.passages[pid].doc_id if pid in kg.passages else ""),
                    "section": getattr(kg.passages.get(pid), "section", "narrative"),
                    "doc_keys": getattr(kg.passages.get(pid), "doc_keys", []),
                    "chunk_index": getattr(kg.passages.get(pid), "chunk_index", 0),
                }
                for pid in kg.passage_ids
            ]
            opensearch_store.index_passages(os_docs)
        except Exception as e:
            logger.warning(f"OpenSearch index_passages failed (continuing): {e}")

    passage_data = {}
    for pid, passage in kg.passages.items():
        passage_data[pid] = {
            "content": passage.content,
            "doc_id": passage.doc_id,
            "chunk_index": passage.chunk_index,
            "section": getattr(passage, "section", "narrative"),
            "doc_keys": getattr(passage, "doc_keys", []),
            "relation_ids": [t.relation_id for t in passage.triplets],
        }
    redis_store.store_passages(passage_data)
    redis_store.store_triplets(kg.triplets, kg.entity_name_to_id)

    # Store phi index — already keyed by relation_id
    redis_store.store_phi(dict(kg.triple_to_passage_index))

    redis_store.store_meta({
        "triplet_count": len(kg.triplets),
        "entity_count": len(kg.entities),
        "passage_count": len(kg.passages),
        "entities": list(kg.entities),
        "entity_name_to_id": dict(kg.entity_name_to_id),
    })

    logger.info("KG pushed to all persistent stores successfully")


async def load_kg_from_persistent_stores(neo4j_store, triplet_vdb, passage_vdb, redis_store):
    """Load KG from persistent stores including triplet index mappings for retrieval."""
    logger.info("Loading KG from persistent stores...")

    redis_stats = redis_store.get_stats()
    if redis_stats["triplets"] == 0:
        logger.info("No data in persistent stores — KG is empty")
        return None

    kg = KnowledgeGraph()
    meta = redis_store.get_all_meta()
    entities_list = meta.get("entities", [])
    kg.stored_entity_count = int(meta.get("entity_count", len(entities_list)))
    kg.stored_triplet_count = int(meta.get("triplet_count", redis_stats.get("triplets", 0)))
    kg.stored_passage_count = int(meta.get("passage_count", redis_stats.get("passages", 0)))
    kg.stored_phi_count = int(meta.get("triple_to_passage_entries", redis_stats.get("phi_entries", 0)))

    # Load triplets from Redis to rebuild relation_id_to_index (needed for pair precompute & remapping)
    try:
        all_triplets = redis_store.get_all_triplets()
        for t_data in all_triplets:
            idx = len(kg.triplets)
            t = Triplet(
                head=t_data.get("head", ""),
                relation=t_data.get("relation", ""),
                tail=t_data.get("tail", ""),
                description=t_data.get("description", ""),
                head_id=t_data.get("head_id", ""),
                tail_id=t_data.get("tail_id", ""),
            )
            kg.triplets.append(t)
            rid = t_data.get("relation_id") or t.relation_id
            kg.relation_id_to_index[rid] = idx
        logger.info("  Loaded %d triplets → relation_id_to_index built", len(kg.triplets))
    except Exception as e:
        logger.warning("  Could not load triplets from Redis: %s", e)

    # Load entity_name_to_id from meta
    entity_name_to_id = meta.get("entity_name_to_id", {})
    if entity_name_to_id:
        kg.entity_name_to_id = entity_name_to_id

    # Load triple_to_passage_index (phi) from Redis for logical retrieval
    try:
        phi = redis_store.get_all_phi()
        if phi:
            kg.triple_to_passage_index = phi
            logger.info("  Loaded phi index: %d entries", len(phi))
    except Exception as e:
        logger.warning("  Could not load phi index from Redis: %s", e)

    try:
        t_count = await triplet_vdb.count()
        p_count = await passage_vdb.count()
        logger.info(
            "  pgvector: %s triplet embeddings, %s passage embeddings "
            "(queried on demand, not loaded in-memory)",
            t_count,
            p_count,
        )
    except Exception:
        logger.info("  pgvector: embedding counts unavailable (will query on demand)")

    logger.info(
        "KG loaded: %s entities, %s triplets, %s passages, %s phi entries",
        kg.stored_entity_count,
        len(kg.triplets),
        kg.stored_passage_count,
        len(kg.triple_to_passage_index),
    )
    return kg
