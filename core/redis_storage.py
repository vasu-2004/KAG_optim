"""
core/redis_storage.py  –  Redis KV Storage for adt_KAG
=====================================================
Persistent key-value storage using Redis hashes (same pattern as KAG2).
Hash keys:
    kv:adt_kag_passages        — passage_id → {content, doc_id, chunk_index}
    kv:adt_kag_triplets        — triplet_key → {head, relation, tail, index}
    kv:adt_kag_phi             — triplet_key → [{passage_id, weight}, ...]
    kv:adt_kag_meta            — metadata (triplet_count, entity_count, etc.)
"""
from __future__ import annotations
import json
import logging
from typing import Any
from redis import Redis
from core.config import get_kag_settings
logger = logging.getLogger("adt_KAG")


# -- Shared Redis connection --------------------------------------------------
_REDIS_POOL: Redis | None = None
ADT_KAG_PASSAGES_KEY = "kv:adt_kag_passages"
ADT_KAG_TRIPLETS_KEY = "kv:adt_kag_triplets"
ADT_KAG_PHI_KEY = "kv:adt_kag_phi"
ADT_KAG_META_KEY = "kv:adt_kag_meta"
ADT_KAG_ENTITY_RELATIONS_KEY = "kv:adt_kag_entity_relations"
ADT_KAG_SUBGRAPH_ENTITIES_KEY = "kv:adt_kag_subgraph_entities"
ALL_ADT_KAG_KEYS = [
    ADT_KAG_PASSAGES_KEY,
    ADT_KAG_TRIPLETS_KEY,
    ADT_KAG_PHI_KEY,
    ADT_KAG_META_KEY,
    ADT_KAG_ENTITY_RELATIONS_KEY,
    ADT_KAG_SUBGRAPH_ENTITIES_KEY,
]


def _get_redis() -> Redis:
    """Return a shared Redis connection (lazy-initialised)."""
    global _REDIS_POOL
    if _REDIS_POOL is None:
        cfg = get_kag_settings()
        host = cfg.redis_host
        port = int(cfg.redis_port)
        db = int(cfg.redis_db)
        pwd = cfg.redis_password or None
        logger.info(
            "[db-env] Redis connecting → host=%s  port=%s  db=%s  password=%s",
            host, port, db, "***" if pwd else "(none)",
        )
        _REDIS_POOL = Redis(
            host=host, port=port, db=db, password=pwd,
            decode_responses=True,
        )
        try:
            _REDIS_POOL.ping()
        except Exception as exc:
            _REDIS_POOL = None
            raise ConnectionError(
                f"Redis unavailable at {host}:{port} — {exc}"
            ) from exc
        logger.info(f"Redis connected: {host}:{port} db={db}")
    return _REDIS_POOL


def flush_adt_kag_redis():
    """Delete all adt_KAG kv:* hash keys from Redis."""
    global _REDIS_POOL
    if _REDIS_POOL is None:
        try:
            _get_redis()
        except Exception:
            return
    if _REDIS_POOL is not None:
        try:
            deleted = 0
            for key in ALL_ADT_KAG_KEYS:
                if _REDIS_POOL.exists(key):
                    _REDIS_POOL.delete(key)
                    deleted += 1
            # Also delete any kv:adt_kag_* keys
            extra = _REDIS_POOL.keys("kv:adt_kag_*")
            if extra:
                _REDIS_POOL.delete(*extra)
                deleted += len(extra)
            logger.info(f"Redis: deleted {deleted} adt_KAG hash(es)")
        except Exception as e:
            logger.warning(f"Redis flush error: {e}")


def close_redis():
    """Close the shared Redis connection."""
    global _REDIS_POOL
    if _REDIS_POOL is not None:
        try:
            _REDIS_POOL.close()
            logger.info("Redis connection closed")
        except Exception as e:
            logger.warning(f"Redis close error: {e}")
        finally:
            _REDIS_POOL = None


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  AdtKagRedisStorage
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
class AdtKagRedisStorage:
    """
    Redis-backed KV store for adt_KAG.
    Stores passages, triplets, Triple-to-Passage Index Φ, and metadata.
    """
    def __init__(self):
        self._r = _get_redis()
        self._log_counts()
    def _log_counts(self):
        for key in ALL_ADT_KAG_KEYS:
            count = self._r.hlen(key)
            if count > 0:
                logger.info(f"Redis[{key}] has {count} entries")
    # -- Passages ----------------------------------------------------------
    def store_passages(self, passages: dict):
        """
        Store passages: passage_id → {content, doc_id, chunk_index, triplet_keys}
        """
        if not passages:
            return
        pipeline = self._r.pipeline()
        for pid, pdata in passages.items():
            pipeline.hset(ADT_KAG_PASSAGES_KEY, pid, json.dumps(pdata, ensure_ascii=False))
        pipeline.execute()
        logger.info(f"Redis: stored {len(passages)} passages")
    def get_passage(self, passage_id: str) -> dict | None:
        raw = self._r.hget(ADT_KAG_PASSAGES_KEY, passage_id)
        if raw is None:
            return None
        return json.loads(raw)

    def get_passages_bulk(self, passage_ids: list[str]) -> dict[str, dict]:
        """Return a subset of passages keyed by passage_id."""
        if not passage_ids:
            return {}
        raw_values = self._r.hmget(ADT_KAG_PASSAGES_KEY, passage_ids)
        passages: dict[str, dict] = {}
        for passage_id, raw in zip(passage_ids, raw_values):
            if raw is not None:
                passages[passage_id] = json.loads(raw)
        return passages

    def get_all_passages(self) -> dict[str, dict]:
        """Return all passages as {passage_id: data}."""
        raw = self._r.hgetall(ADT_KAG_PASSAGES_KEY)
        return {k: json.loads(v) for k, v in raw.items()}
    # -- Triplets ----------------------------------------------------------
    def store_triplets(self, triplets: list, entity_name_to_id: dict = None):
        """
        Store triplet metadata: relation_id → {head, relation, tail, description, keywords, head_id, tail_id, index}
        """
        if not triplets:
            return
        entity_name_to_id = entity_name_to_id or {}
        pipeline = self._r.pipeline()
        for idx, t in enumerate(triplets):
            head_id = getattr(t, "head_id", "") or entity_name_to_id.get(t.head.lower().strip(), "")
            tail_id = getattr(t, "tail_id", "") or entity_name_to_id.get(t.tail.lower().strip(), "")
            data = {
                "head": t.head, "relation": t.relation, "tail": t.tail,
                "description": getattr(t, "description", ""),
                "keywords": getattr(t, "keywords", ""),
                "relation_id": t.relation_id,
                "head_id": head_id,
                "tail_id": tail_id,
                "index": idx,
            }
            pipeline.hset(ADT_KAG_TRIPLETS_KEY, t.relation_id, json.dumps(data, ensure_ascii=False))
        pipeline.execute()
        logger.info(f"Redis: stored {len(triplets)} triplets")
    def get_triplet(self, triplet_key: str) -> dict | None:
        raw = self._r.hget(ADT_KAG_TRIPLETS_KEY, triplet_key)
        if raw is None:
            return None
        return json.loads(raw)
    def get_all_triplets(self) -> list[dict]:
        """Return all triplets sorted by index."""
        raw = self._r.hgetall(ADT_KAG_TRIPLETS_KEY)
        triplets = [json.loads(v) for v in raw.values()]
        triplets.sort(key=lambda t: t.get("index", 0))
        return triplets

    def get_triplets_by_relation_ids(self, relation_ids: list[str]) -> list[dict]:
        """Return triplet metadata for the provided relation IDs, preserving request order."""
        if not relation_ids:
            return []
        raw_values = self._r.hmget(ADT_KAG_TRIPLETS_KEY, relation_ids)
        triplets = []
        for raw in raw_values:
            if raw is not None:
                triplets.append(json.loads(raw))
        return triplets

    def get_triplet_count(self) -> int:
        return self._r.hlen(ADT_KAG_TRIPLETS_KEY)
    # -- Triple-to-Passage Index Φ -----------------------------------------
    def store_phi(self, phi: dict[str, list]):
        """
        Store Triple-to-Passage Index:
        triplet_key → [{passage_id, weight}, ...]
        """
        if not phi:
            return
        pipeline = self._r.pipeline()
        for key, entries in phi.items():
            serialized = [{"passage_id": e.passage_id, "weight": e.weight} for e in entries]
            pipeline.hset(ADT_KAG_PHI_KEY, key, json.dumps(serialized, ensure_ascii=False))
        pipeline.execute()
        logger.info(f"Redis: stored Φ index with {len(phi)} entries")
    def get_phi_entry(self, triplet_key: str) -> list[dict]:
        raw = self._r.hget(ADT_KAG_PHI_KEY, triplet_key)
        if raw is None:
            return []
        return json.loads(raw)

    def get_phi_entries_bulk(self, relation_ids: list[str]) -> dict[str, list[dict]]:
        """Return a subset of the Triple-to-Passage index keyed by relation_id."""
        if not relation_ids:
            return {}
        raw_values = self._r.hmget(ADT_KAG_PHI_KEY, relation_ids)
        phi_entries: dict[str, list[dict]] = {}
        for relation_id, raw in zip(relation_ids, raw_values):
            if raw is not None:
                phi_entries[relation_id] = json.loads(raw)
        return phi_entries

    def get_all_phi(self) -> dict[str, list[dict]]:
        """Return the entire Triple-to-Passage Index."""
        raw = self._r.hgetall(ADT_KAG_PHI_KEY)
        return {k: json.loads(v) for k, v in raw.items()}

    # -- Entity relation index / subgraph cache ---------------------------
    def store_entity_relations(self, entity_relations: dict[str, list[str]]):
        """Store entity_id -> relation_ids incident to that entity."""
        if not entity_relations:
            return
        pipeline = self._r.pipeline()
        for entity_id, relation_ids in entity_relations.items():
            pipeline.hset(
                ADT_KAG_ENTITY_RELATIONS_KEY,
                entity_id,
                json.dumps(sorted(set(relation_ids)), ensure_ascii=False),
            )
        pipeline.execute()
        logger.info(f"Redis: stored incident relation index for {len(entity_relations)} entities")

    def get_entity_relations_bulk(self, entity_ids: list[str]) -> dict[str, list[str]]:
        """Return entity_id -> relation_ids for all requested entities found in Redis."""
        if not entity_ids:
            return {}
        raw_values = self._r.hmget(ADT_KAG_ENTITY_RELATIONS_KEY, entity_ids)
        result: dict[str, list[str]] = {}
        for entity_id, raw in zip(entity_ids, raw_values):
            if raw is not None:
                result[entity_id] = json.loads(raw)
        return result

    def store_subgraph_entities(self, subgraph_entities: dict[str, list[str]]):
        """Store cached cumulative subgraph entity IDs keyed by entity_id|hop_depth."""
        if not subgraph_entities:
            return
        pipeline = self._r.pipeline()
        for cache_key, entity_ids in subgraph_entities.items():
            pipeline.hset(
                ADT_KAG_SUBGRAPH_ENTITIES_KEY,
                cache_key,
                json.dumps(sorted(set(entity_ids)), ensure_ascii=False),
            )
        pipeline.execute()
        logger.info(f"Redis: stored subgraph cache entries: {len(subgraph_entities)}")

    def get_subgraph_entities_bulk(self, entity_ids: list[str], n_hops: int) -> dict[str, list[str]]:
        """Return cached cumulative subgraph entity IDs for each entity_id at the requested hop depth."""
        if not entity_ids:
            return {}
        cache_keys = [f"{entity_id}|{n_hops}" for entity_id in entity_ids]
        raw_values = self._r.hmget(ADT_KAG_SUBGRAPH_ENTITIES_KEY, cache_keys)
        result: dict[str, list[str]] = {}
        for entity_id, raw in zip(entity_ids, raw_values):
            if raw is not None:
                result[entity_id] = json.loads(raw)
        return result

    # -- Metadata ----------------------------------------------------------
    def store_meta(self, meta: dict):
        """Store metadata key-value pairs."""
        pipeline = self._r.pipeline()
        for k, v in meta.items():
            pipeline.hset(ADT_KAG_META_KEY, k, json.dumps(v))
        pipeline.execute()
    def get_meta(self, key: str) -> Any:
        raw = self._r.hget(ADT_KAG_META_KEY, key)
        if raw is None:
            return None
        return json.loads(raw)
    def get_all_meta(self) -> dict:
        raw = self._r.hgetall(ADT_KAG_META_KEY)
        return {k: json.loads(v) for k, v in raw.items()}
    # -- Stats --------------------------------------------------------------
    def get_stats(self) -> dict:
        return {
            "passages": self._r.hlen(ADT_KAG_PASSAGES_KEY),
            "triplets": self._r.hlen(ADT_KAG_TRIPLETS_KEY),
            "phi_entries": self._r.hlen(ADT_KAG_PHI_KEY),
        }
    # -- Flush & Close -----------------------------------------------------
    def flush(self):
        flush_adt_kag_redis()
    def close(self):
        close_redis()
