"""
core/pg_vector_storage.py  –  PostgreSQL pgvector Storage for adt_KAG
====================================================================
Persistent vector storage using PostgreSQL + pgvector extension.
Stores triplet embeddings and passage embeddings in separate tables.
Tables
------
    adt_kag_vectors_triplets (
        id          TEXT PRIMARY KEY,        -- triplet_key hash
        content     TEXT,                    -- serialized triplet text
        embedding   VECTOR(dim),
        metadata    JSONB DEFAULT '{}'       -- {head, relation, tail, index}
    )
    adt_kag_vectors_passages (
        id          TEXT PRIMARY KEY,        -- passage_id
        content     TEXT,                    -- passage text
        embedding   VECTOR(dim),
        metadata    JSONB DEFAULT '{}'       -- {doc_id, chunk_index}
    )
"""
from __future__ import annotations
import asyncio
import hashlib
import json
import logging
import time
from typing import Any, List, Optional
import numpy as np
from core.config import get_kag_settings
logger = logging.getLogger("adt_KAG")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  PostgreSQL Configuration (reuses KAG2 env vars)
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
def _get_pg_config() -> dict:
    cfg = get_kag_settings()
    pg_uri = (cfg.pg_uri or "").strip()
    if pg_uri:
        return {"dsn": pg_uri}
    pg_user = cfg.pg_user or cfg.adt_pg_db_user
    pg_password = cfg.pg_password or cfg.adt_pg_db_password
    pg_host = cfg.pg_host or cfg.adt_pg_db_host
    pg_port = str(cfg.pg_port or cfg.adt_pg_db_port)
    pg_database = cfg.pg_database
    return {
        "dsn": (
            f"postgresql://{pg_user}"
            f":{pg_password}"
            f"@{pg_host}"
            f":{pg_port}"
            f"/{pg_database}"
        )
    }


# -- Shared connection pool ---------------------------------------------------
_SHARED_PG_POOL: Any = None
_SHARED_PG_POOL_LOCK: asyncio.Lock | None = None


def _get_pg_pool_lock() -> asyncio.Lock:
    global _SHARED_PG_POOL_LOCK
    if _SHARED_PG_POOL_LOCK is None:
        _SHARED_PG_POOL_LOCK = asyncio.Lock()
    return _SHARED_PG_POOL_LOCK


async def _get_shared_pool():
    global _SHARED_PG_POOL
    lock = _get_pg_pool_lock()
    async with lock:
        if _SHARED_PG_POOL is not None:
            return _SHARED_PG_POOL
        import asyncpg
        pg_config = _get_pg_config()
        dsn = pg_config["dsn"]
        _SHARED_PG_POOL = await asyncio.wait_for(
            asyncpg.create_pool(dsn, min_size=2, max_size=10),
            timeout=30,
        )
        logger.info(f"PgVector pool connected → {dsn.split('@')[-1]}")
        return _SHARED_PG_POOL


async def close_shared_pg_pool():
    global _SHARED_PG_POOL
    if _SHARED_PG_POOL is not None:
        await _SHARED_PG_POOL.close()
        _SHARED_PG_POOL = None
        logger.info("PgVector pool closed")


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  AdtKagPgVectorStorage
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
class AdtKagPgVectorStorage:
    """
    Vector Storage for adt_KAG using PostgreSQL pgvector.
    Manages two tables: adt_kag_vectors_triplets, adt_kag_vectors_passages.
    """
    def __init__(self, namespace: str = "triplets"):
        self.namespace = namespace
        self._table_name = f"adt_kag_vectors_{namespace}".replace("-", "_")
        self._pool: Any = None
        self._initialized = False
        self.cosine_threshold = 0.2
        logger.info(f"PgVector[{self.namespace}] → table={self._table_name}")
    async def _ensure_pool(self):
        if self._pool is not None and self._initialized:
            return
        try:
            self._pool = await _get_shared_pool()
        except asyncio.TimeoutError:
            raise ConnectionError(f"PostgreSQL connection timed out for {self.namespace}")
        except Exception as e:
            raise ConnectionError(f"PostgreSQL connection failed for {self.namespace}: {e}")
        if not self._initialized:
            await self._init_table()
            self._initialized = True
    async def _init_table(self):
        """Create pgvector extension and table."""
        # Detect embedding dimension from the active embedding provider
        from .llm_bridge import get_embedding_dim
        dim = get_embedding_dim()
        async with self._pool.acquire() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        existing_dim = await self._get_existing_vector_dim()
        if existing_dim is not None and existing_dim != dim:
            logger.warning(
                f"PgVector[{self.namespace}] dimension mismatch: existing={existing_dim}, expected={dim}. "
                f"Recreating {self._table_name}."
            )
            async with self._pool.acquire() as conn:
                await conn.execute(f"DROP TABLE IF EXISTS {self._table_name}")
        async with self._pool.acquire() as conn:
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {self._table_name} (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding vector({dim}),
                    metadata JSONB DEFAULT '{{}}'::jsonb
                )
            """)
        try:
            async with self._pool.acquire() as conn:
                await conn.execute(f"""
                    CREATE INDEX IF NOT EXISTS idx_{self._table_name}_embedding
                    ON {self._table_name}
                    USING hnsw (embedding vector_cosine_ops)
                """)
        except Exception as e:
            logger.warning(f"PgVector[{self.namespace}] index deferred: {e}")
        logger.info(f"PgVector[{self.namespace}] table ready: {self._table_name}")
    async def _get_existing_vector_dim(self) -> Optional[int]:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE c.relname = $1
                  AND n.nspname = current_schema()
                  AND a.attname = 'embedding'
                  AND a.attnum > 0
                  AND NOT a.attisdropped
                """,
                self._table_name,
            )
        if not row or not row["vector_type"]:
            return None
        vector_type = row["vector_type"]
        if not vector_type.startswith("vector(") or not vector_type.endswith(")"):
            return None
        try:
            return int(vector_type[len("vector("):-1])
        except ValueError:
            return None
    async def upsert_embeddings(
        self,
        ids: list[str],
        contents: list[str],
        embeddings: np.ndarray,
        metadata_list: list[dict] | None = None,
    ):
        """Upsert vectors into the table."""
        await self._ensure_pool()
        if metadata_list is None:
            metadata_list = [{}] * len(ids)
        logger.info(f"PgVector[{self.namespace}] upserting {len(ids)} vectors")
        async with self._pool.acquire() as conn:
            for i in range(0, len(ids), 500):
                batch_end = min(i + 500, len(ids))
                for j in range(i, batch_end):
                    emb_str = "[" + ",".join(str(float(x)) for x in embeddings[j]) + "]"
                    meta_json = json.dumps(metadata_list[j])
                    await conn.execute(
                        f"""
                        INSERT INTO {self._table_name} (id, content, embedding, metadata)
                        VALUES ($1, $2, $3::vector, $4::jsonb)
                        ON CONFLICT (id) DO UPDATE SET
                            content = EXCLUDED.content,
                            embedding = EXCLUDED.embedding,
                            metadata = EXCLUDED.metadata
                        """,
                        ids[j], contents[j], emb_str, meta_json,
                    )
        logger.info(f"PgVector[{self.namespace}] upserted {len(ids)} vectors")
    async def query_similar(self, query_embedding: np.ndarray, top_k: int = 10,
                            doc_filter: str | None = None) -> list[dict]:
        """Find top_k most similar vectors by cosine similarity.

        ``doc_filter`` optionally scopes the search to a single document via the
        ``metadata->>'doc_id'`` field (used when a query names a specific document).
        """
        await self._ensure_pool()
        emb_str = "[" + ",".join(str(float(x)) for x in query_embedding) + "]"
        async with self._pool.acquire() as conn:
            if doc_filter:
                rows = await conn.fetch(
                    f"""
                    SELECT id, content, metadata,
                           1 - (embedding <=> $1::vector) AS similarity
                    FROM {self._table_name}
                    WHERE 1 - (embedding <=> $1::vector) > $2
                      AND metadata->>'doc_id' = $4
                    ORDER BY embedding <=> $1::vector
                    LIMIT $3
                    """,
                    emb_str,
                    self.cosine_threshold,
                    top_k,
                    doc_filter,
                )
            else:
                rows = await conn.fetch(
                    f"""
                    SELECT id, content, metadata,
                           1 - (embedding <=> $1::vector) AS similarity
                    FROM {self._table_name}
                    WHERE 1 - (embedding <=> $1::vector) > $2
                    ORDER BY embedding <=> $1::vector
                    LIMIT $3
                    """,
                    emb_str,
                    self.cosine_threshold,
                    top_k,
                )
        results = []
        for row in rows:
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            results.append({
                "id": row["id"],
                "content": row["content"],
                "similarity": float(row["similarity"]),
                **meta,
            })
        return results

    async def get_embeddings_by_contents(self, contents: list[str]) -> dict[str, np.ndarray]:
        """Fetch stored embeddings for exact content matches."""
        await self._ensure_pool()
        if not contents:
            return {}

        unique_contents = list(dict.fromkeys(contents))
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT content, embedding::text AS embedding
                FROM {self._table_name}
                WHERE content = ANY($1::text[])
                """,
                unique_contents,
            )

        embeddings: dict[str, np.ndarray] = {}
        for row in rows:
            emb_str = row["embedding"]
            if not emb_str:
                continue
            emb_vals = [float(x) for x in emb_str.strip("[]").split(",")]
            embeddings[row["content"]] = np.array(emb_vals, dtype=np.float32)
        return embeddings

    async def get_all_embeddings(self) -> tuple[list[str], list[str], np.ndarray | None, list[dict]]:
        """
        Load all embeddings from the table.
        Returns: (ids, contents, embeddings_matrix, metadata_list)
        """
        await self._ensure_pool()
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT id, content, embedding::text, metadata FROM {self._table_name} ORDER BY id"
            )
        if not rows:
            return [], [], None, []
        ids = []
        contents = []
        embeddings = []
        meta_list = []
        for row in rows:
            ids.append(row["id"])
            contents.append(row["content"])
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            meta_list.append(meta)
            # Parse embedding string "[0.1,0.2,...]"
            emb_str = row["embedding"]
            if emb_str:
                emb_vals = [float(x) for x in emb_str.strip("[]").split(",")]
                embeddings.append(emb_vals)
        emb_matrix = np.array(embeddings, dtype=np.float32) if embeddings else None
        return ids, contents, emb_matrix, meta_list
    async def count(self) -> int:
        await self._ensure_pool()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(f"SELECT count(*) AS cnt FROM {self._table_name}")
            return row["cnt"] if row else 0

    async def warmup(self) -> dict:
        """Pre-open the pgvector pool and run a tiny query against the namespace table."""
        pool_started = time.perf_counter()
        await self._ensure_pool()
        ensure_pool_seconds = round(time.perf_counter() - pool_started, 3)

        query_started = time.perf_counter()
        async with self._pool.acquire() as conn:
            await conn.execute("SELECT 1")
            row = await conn.fetchrow(f"SELECT id FROM {self._table_name} LIMIT 1")
        sample_query_seconds = round(time.perf_counter() - query_started, 3)

        return {
            "ensure_pool_seconds": ensure_pool_seconds,
            "sample_query_seconds": sample_query_seconds,
            "sample_id": row["id"] if row else None,
        }

    async def truncate(self):
        """Delete all rows without dropping the table."""
        await self._ensure_pool()
        async with self._pool.acquire() as conn:
            await conn.execute(f"TRUNCATE TABLE {self._table_name}")
        logger.info(f"PgVector[{self.namespace}] truncated")
    async def drop(self):
        """Drop the entire table."""
        if self._pool is None:
            return
        async with self._pool.acquire() as conn:
            await conn.execute(f"DROP TABLE IF EXISTS {self._table_name}")
        self._initialized = False
        logger.info(f"PgVector[{self.namespace}] dropped")
    async def close(self):
        self._pool = None
        self._initialized = False
