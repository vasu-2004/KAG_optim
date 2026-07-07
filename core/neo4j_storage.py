"""
core/neo4j_storage.py  –  Neo4j Graph Storage for adt_KAG
==========================================================
Persistent graph storage using Neo4j HTTP Query API.
Stores adt_KAG entities as :Entity nodes and triplets as :RELATION edges.
Schema
------
    (:Entity {
        node_id: str,       -- ent-{hash of name+description} (MERGE key + unique constraint)
        entity_name: str,  -- lowercase entity name (indexed for lookups)
        entity_type: str,  -- person, organization, geo, event, category
        description: str,  -- LLM-extracted entity description
    })
    [:RELATION {
        relation_id: str,  -- rel-{hash of key+description} (stored for cache; NOT MERGE key)
        head: str,
        relation: str,
        tail: str,
        description: str,  -- relationship description
        keywords: str,     -- relationship keywords
    }]
    One :RELATION edge per (src, tgt) pair — enforced by MERGE (src)-[r:RELATION]->(tgt).
    Entities and edges are matched by node_id for deterministic, collision-free merges.
HTTP Query API
--------------
    POST  https://{host}/db/{database}/query/v2
    Body: {"statement": "CYPHER", "parameters": {...}}
"""
from __future__ import annotations
import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from neo4j import AsyncGraphDatabase, GraphDatabase
from neo4j.exceptions import ServiceUnavailable, SessionExpired
from models.schemas import Triplet, make_entity_id
from core.config import get_kag_settings
logger = logging.getLogger("adt_KAG")


def _merge_unique_phrases(*values: str, separator: str = " and ") -> str:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        for piece in (value or "").split(separator):
            normalized = piece.strip()
            if not normalized:
                continue
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(normalized)
    return separator.join(merged)


def _merge_unique_csv(*values: str) -> str:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        for piece in (value or "").split(","):
            normalized = piece.strip()
            if not normalized:
                continue
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append(normalized)
    return ", ".join(merged)


def _merge_unique_text(*values: str) -> str:
    merged: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = (value or "").strip()
        if not normalized:
            continue
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        merged.append(normalized)
    return " ".join(merged)


def _merge_triplet_payload(existing: Triplet, incoming: Triplet) -> Triplet:
    relation = _merge_unique_phrases(existing.relation, incoming.relation)
    description = _merge_unique_text(existing.description, incoming.description)
    keywords = _merge_unique_csv(existing.keywords, incoming.keywords)
    return Triplet(
        head=existing.head or incoming.head,
        relation=relation or incoming.relation,
        tail=existing.tail or incoming.tail,
        description=description,
        keywords=keywords,
        head_id=existing.head_id or incoming.head_id,
        tail_id=existing.tail_id or incoming.tail_id,
    )


# ===========================================================================
#  Neo4j Configuration (reuses KAG2 env vars)
# ===========================================================================
def _is_truthy_env(name: str) -> bool:
    if name == "NEO4J_FORCE_DIRECT_BOLT":
        return bool(get_kag_settings().neo4j_force_direct_bolt)
    return False


def _normalize_neo4j_uri(uri: str) -> str:
    normalized = uri.strip()
    if not normalized:
        raise ValueError("NEO4J_URI is required")

    if _is_truthy_env("NEO4J_FORCE_DIRECT_BOLT"):
        if normalized.startswith("neo4j+ssc://"):
            return "bolt+ssc://" + normalized[len("neo4j+ssc://"):]
        if normalized.startswith("neo4j+s://"):
            return "bolt+s://" + normalized[len("neo4j+s://"):]
        if normalized.startswith("neo4j://"):
            return "bolt://" + normalized[len("neo4j://"):]

    return normalized


def _extract_neo4j_host(uri: str) -> str:
    host = uri
    for prefix in (
        "bolt+ssc://",
        "bolt+s://",
        "bolt://",
        "neo4j+ssc://",
        "neo4j+s://",
        "neo4j://",
    ):
        if host.startswith(prefix):
            host = host[len(prefix):]
            break
    return host.split(":", 1)[0]


def _get_neo4j_config() -> dict:
    cfg = get_kag_settings()
    uri = cfg.neo4j_uri
    if not uri:
        raise ValueError("NEO4J_URI is required")
    driver_uri = _normalize_neo4j_uri(uri)
    host = _extract_neo4j_host(driver_uri)
    return {
        "uri": uri,
        "driver_uri": driver_uri,
        "host": host,
        "username": cfg.neo4j_username,
        "password": cfg.neo4j_password,
        "database": cfg.neo4j_database,
    }


def _record_to_dict(record) -> dict:
    return {key: value for key, value in record.items()}


# ===========================================================================
#  AdtKagNeo4jStorage
# ===========================================================================
class AdtKagNeo4jStorage:
    """
    Neo4j graph backend for adt_KAG.
    Entities → :Entity nodes (MERGE key = node_id).
    Triplets → :RELATION edges (MERGE key = src/tgt node pair).
    entity_name indexed for name-based lookups.
    """
    def __init__(self):
        cfg = _get_neo4j_config()
        self._uri = cfg["uri"]
        self._driver_uri = cfg["driver_uri"]
        self._database = cfg["database"]
        auth = (cfg["username"], cfg["password"])
        self._driver = GraphDatabase.driver(self._driver_uri, auth=auth)
        self._async_driver = AsyncGraphDatabase.driver(self._driver_uri, auth=auth)
        # relation_id → position in triplet list (set via set_triplets_cache)
        self._rid_to_idx: Dict[str, int] = {}
        logger.info(
            "AdtKagNeo4jStorage → uri=%s driver_uri=%s db=%s",
            self._uri,
            self._driver_uri,
            self._database,
        )
    def set_triplets_cache(self, triplets: list):
        """Build relation_id → triplet_index cache for adjacency queries."""
        self._rid_to_idx = {t.relation_id: i for i, t in enumerate(triplets)}
        logger.debug(f"[Neo4j] Triplets cache built: {len(self._rid_to_idx)} entries")

    async def _run(self, cypher: str, parameters: dict | None = None) -> list[dict]:
        last_err: Exception | None = None
        for attempt in range(1, 4):
            try:
                async with self._async_driver.session(database=self._database) as session:
                    result = await session.run(cypher, parameters or {})
                    return [_record_to_dict(record) async for record in result]
            except (ServiceUnavailable, SessionExpired, OSError) as exc:
                last_err = exc
                if attempt < 3:
                    wait = 2 * attempt
                    logger.warning(f"[Neo4j] Bolt async attempt {attempt}/3 failed: {exc}. Retrying in {wait}s...")
                    await asyncio.sleep(wait)
        raise ConnectionError(f"Neo4j unavailable after 3 attempts: {last_err}")
    def _run_sync(self, cypher: str, parameters: dict | None = None) -> list[dict]:
        with self._driver.session(database=self._database) as session:
            result = session.run(cypher, parameters or {})
            return [_record_to_dict(record) for record in result]

    def _get_existing_edges_by_pairs(self, pairs: list[dict]) -> dict[tuple[str, str], Triplet]:
        if not pairs:
            return {}
        rows = self._run_sync(
            """
            UNWIND $pairs AS pair
            MATCH (src:Entity {node_id: pair.head_id})-[r:RELATION]->(tgt:Entity {node_id: pair.tail_id})
            RETURN src.node_id AS head_id,
                   tgt.node_id AS tail_id,
                   r.head AS head,
                   r.relation AS relation,
                   r.tail AS tail,
                   r.description AS description,
                   r.keywords AS keywords
            """,
            {"pairs": pairs},
        )
        existing: dict[tuple[str, str], Triplet] = {}
        for row in rows:
            existing[(row["head_id"], row["tail_id"])] = Triplet(
                head=row.get("head", ""),
                relation=row.get("relation", ""),
                tail=row.get("tail", ""),
                description=row.get("description", ""),
                keywords=row.get("keywords", ""),
                head_id=row.get("head_id", ""),
                tail_id=row.get("tail_id", ""),
            )
        return existing

    # -- Push --------------------------------------------------------------
    def push_entities_and_triplets(
        self,
        entities: set,
        triplets: list,
        entity_descriptions: dict = None,
        entity_types: dict = None,
        entity_name_to_id: dict = None,
    ):
        """
        Push entities as :Entity nodes and triplets as :RELATION edges.
        Uses MERGE for idempotent upserts.
        MERGE key for Entity   = node_id (ent-{hash}), unique per name+description.
        MERGE key for RELATION = (src, tgt) node pair — guarantees ONE edge per pair.
        relation_id stored as a property for the adjacency cache (not as merge key).
        """
        entity_descriptions = entity_descriptions or {}
        entity_types = entity_types or {}
        entity_name_to_id = entity_name_to_id or {}

        # Build entity_name_to_id if caller didn't supply it
        if not entity_name_to_id:
            for ent in entities:
                ent_lower = ent.lower().strip()
                desc = entity_descriptions.get(ent_lower, "")
                etype = entity_types.get(ent_lower, "")
                entity_name_to_id[ent_lower] = make_entity_id(ent_lower, desc, entity_type=etype)

        # Drop old entity_name constraint if it exists (migration to ID-based MERGE)
        try:
            self._run_sync("DROP CONSTRAINT entity_name_unique IF EXISTS")
        except Exception:
            pass

        # Unique constraint on node_id (our MERGE key)
        try:
            self._run_sync(
                "CREATE CONSTRAINT entity_node_id_unique IF NOT EXISTS "
                "FOR (e:Entity) REQUIRE e.node_id IS UNIQUE"
            )
        except Exception as e:
            logger.warning(f"[Neo4j] Constraint note: {e}")

        # Index on entity_name for efficient name-based lookups
        try:
            self._run_sync(
                "CREATE INDEX entity_name_idx IF NOT EXISTS "
                "FOR (e:Entity) ON (e.entity_name)"
            )
        except Exception as e:
            logger.warning(f"[Neo4j] Index note: {e}")

        # Batch MERGE nodes — node_id is the MERGE key
        logger.info(f"[Neo4j] Pushing {len(entities)} entities...")
        nodes_batch = []
        for ent in entities:
            ent_lower = ent.lower().strip()
            desc = entity_descriptions.get(ent_lower, "")
            nid = entity_name_to_id.get(ent_lower, make_entity_id(ent_lower, desc, entity_type=entity_types.get(ent_lower, "")))
            nodes_batch.append({
                "node_id": nid,
                "entity_name": ent_lower,
                "entity_type": entity_types.get(ent_lower, ""),
                "description": desc,
            })
        for i in range(0, len(nodes_batch), 500):
            batch = nodes_batch[i:i + 500]
            self._run_sync(
                """
                UNWIND $nodes AS node
                MERGE (e:Entity {node_id: node.node_id})
                SET e.entity_name = node.entity_name,
                    e.entity_type = node.entity_type,
                    e.description = node.description
                """,
                {"nodes": batch},
            )

        # Merge incoming edges with existing graph edges so repeated ingestions
        # combine relation payloads instead of overwriting them.
        merged_triplets = triplets
        if triplets:
            incoming_pairs = []
            for t in triplets:
                head_lower = t.head.lower().strip()
                tail_lower = t.tail.lower().strip()
                incoming_pairs.append({
                    "head_id": entity_name_to_id.get(head_lower, make_entity_id(head_lower, "", entity_type=entity_types.get(head_lower, ""))),
                    "tail_id": entity_name_to_id.get(tail_lower, make_entity_id(tail_lower, "", entity_type=entity_types.get(tail_lower, ""))),
                })
            existing_edges = self._get_existing_edges_by_pairs(incoming_pairs)
            merged_by_pair: Dict[Tuple[str, str], Triplet] = {}
            for t in triplets:
                head_lower = t.head.lower().strip()
                tail_lower = t.tail.lower().strip()
                head_id = entity_name_to_id.get(head_lower, make_entity_id(head_lower, "", entity_type=entity_types.get(head_lower, "")))
                tail_id = entity_name_to_id.get(tail_lower, make_entity_id(tail_lower, "", entity_type=entity_types.get(tail_lower, "")))
                t.head_id = t.head_id or head_id
                t.tail_id = t.tail_id or tail_id
                pair = (head_id, tail_id)
                current = merged_by_pair.get(pair) or existing_edges.get(pair)
                merged_by_pair[pair] = _merge_triplet_payload(current, t) if current else t
            merged_triplets = list(merged_by_pair.values())

        # Build relation_id cache for adjacency queries using final edge payloads.
        self.set_triplets_cache(merged_triplets)

        # Batch MERGE edges — ONE :RELATION per (src, tgt) pair
        logger.info(f"[Neo4j] Pushing {len(merged_triplets)} triplet edges...")
        edges_batch = []
        for t in merged_triplets:
            head_lower = t.head.lower().strip()
            tail_lower = t.tail.lower().strip()
            edges_batch.append({
                "head_id": entity_name_to_id.get(head_lower, make_entity_id(head_lower, "", entity_type=entity_types.get(head_lower, ""))),
                "tail_id": entity_name_to_id.get(tail_lower, make_entity_id(tail_lower, "", entity_type=entity_types.get(tail_lower, ""))),
                "relation_id": t.relation_id,
                "head": t.head,
                "relation": t.relation,
                "tail": t.tail,
                "description": getattr(t, "description", ""),
                "keywords": getattr(t, "keywords", ""),
            })
        for i in range(0, len(edges_batch), 500):
            batch = edges_batch[i:i + 500]
            self._run_sync(
                """
                UNWIND $edges AS edge
                MATCH (src:Entity {node_id: edge.head_id})
                MATCH (tgt:Entity {node_id: edge.tail_id})
                MERGE (src)-[r:RELATION]->(tgt)
                SET r.relation_id = edge.relation_id,
                    r.head = edge.head,
                    r.relation = edge.relation,
                    r.tail = edge.tail,
                    r.description = edge.description,
                    r.keywords = edge.keywords
                """,
                {"edges": batch},
            )
        logger.info("[Neo4j] Push complete")
    # -- Query -------------------------------------------------------------
    async def get_adjacency(self, entity_id: str) -> Set[int]:
        """Get triplet indices adjacent to an entity (by node_id) via relation_id cache."""
        rows = await self._run(
            """
            MATCH (e:Entity)-[r:RELATION]-()
            WHERE e.node_id = $entity_id
            RETURN DISTINCT r.relation_id AS rid
            """,
            {"entity_id": entity_id},
        )
        return {self._rid_to_idx[r["rid"]] for r in rows if r["rid"] in self._rid_to_idx}
    async def get_all_entities(self) -> list[str]:
        rows = await self._run("MATCH (e:Entity) RETURN e.entity_name AS name")
        return [r["name"] for r in rows]
    async def get_all_triplets(self) -> list[dict]:
        """Return all triplets as dicts, ordered by relation_id."""
        rows = await self._run(
            """
            MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
            RETURN r.relation_id AS key, r.head AS head, r.relation AS relation,
                   r.tail AS tail
            ORDER BY r.relation_id
            """
        )
        return rows
    async def get_subgraph_for_visualization(
        self,
        hfinal_entity_ids: set[str],
        hfinal_edge_ids: set[tuple[str, str]],
    ) -> dict:
        """
        Return ONLY the H_final subgraph as Cytoscape.js JSON.
        All entities/edges from H_final get role="hfinal" (single highlight color).
        Entities are identified by node_id (ent-xxx).
        """
        if not hfinal_entity_ids:
            return {"nodes": [], "edges": []}
        ids = list(hfinal_entity_ids)
        # Fetch only the relevant nodes from Neo4j by node_id
        node_rows = await self._run(
            """
            MATCH (e:Entity)
            WHERE e.node_id IN $ids
            RETURN e.node_id AS nid, e.entity_name AS entity_name
            """,
            {"ids": ids},
        )
        # Fetch edges BETWEEN relevant nodes only by node_id
        edge_rows = await self._run(
            """
            MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
            WHERE src.node_id IN $ids AND tgt.node_id IN $ids
            RETURN src.node_id AS src_id, tgt.node_id AS tgt_id,
                   src.entity_name AS src_name, tgt.entity_name AS tgt_name,
                   r.relation AS relation, r.relation_id AS relation_id
            """,
            {"ids": ids},
        )
        # Build node_id → entity_name display map
        name_map = {}
        for row in node_rows:
            name_map[row["nid"]] = row.get("entity_name", row["nid"])
        # Include any entity IDs from trace that may not be in Neo4j yet
        for eid in hfinal_entity_ids:
            if eid not in name_map:
                name_map[eid] = eid
        cy_nodes = []
        for nid, name in name_map.items():
            cy_nodes.append({
                "data": {
                    "id": nid,
                    "label": name,
                    "role": "hfinal",
                }
            })
        cy_edges = []
        seen_edges = set()
        for row in edge_rows:
            src_id, tgt_id = row["src_id"], row["tgt_id"]
            edge_id = f"{src_id}→{tgt_id}"
            if edge_id in seen_edges:
                continue
            seen_edges.add(edge_id)
            on_hfinal = (src_id, tgt_id) in hfinal_edge_ids or (tgt_id, src_id) in hfinal_edge_ids
            cy_edges.append({
                "data": {
                    "id": edge_id,
                    "source": src_id,
                    "target": tgt_id,
                    "label": row.get("relation", ""),
                    "role": "hfinal" if on_hfinal else "normal",
                }
            })
        return {"nodes": cy_nodes, "edges": cy_edges}

    async def get_full_graph_for_visualization(self) -> dict:
        """
        Return the entire adt_KAG Neo4j graph as Cytoscape.js JSON.
        All entities and relations are included without requiring a prior query.
        """
        node_rows = await self._run(
            """
            MATCH (e:Entity)
            RETURN e.node_id AS nid, e.entity_name AS entity_name
            ORDER BY e.entity_name, e.node_id
            """
        )
        edge_rows = await self._run(
            """
            MATCH (src:Entity)-[r:RELATION]->(tgt:Entity)
            RETURN src.node_id AS src_id, tgt.node_id AS tgt_id,
                   src.entity_name AS src_name, tgt.entity_name AS tgt_name,
                   r.relation AS relation, r.relation_id AS relation_id
            ORDER BY src.entity_name, tgt.entity_name, r.relation_id
            """
        )

        cy_nodes = [
            {
                "data": {
                    "id": row["nid"],
                    "label": row.get("entity_name", row["nid"]),
                    "role": "normal",
                }
            }
            for row in node_rows
        ]

        cy_edges = []
        seen_edges = set()
        for row in edge_rows:
            src_id, tgt_id = row["src_id"], row["tgt_id"]
            edge_key = (src_id, tgt_id, row.get("relation", ""))
            if edge_key in seen_edges:
                continue
            seen_edges.add(edge_key)
            cy_edges.append({
                "data": {
                    "id": row.get("relation_id") or f"{src_id}→{tgt_id}",
                    "source": src_id,
                    "target": tgt_id,
                    "label": row.get("relation", ""),
                    "role": "normal",
                }
            })

        return {
            "nodes": cy_nodes,
            "edges": cy_edges,
            "meta": {
                "scope": "full_graph",
                "node_count": len(cy_nodes),
                "edge_count": len(cy_edges),
            },
        }
    # -- N-hop Subgraph Retrieval -------------------------------------
    async def get_n_hop_subgraph(
        self,
        seed_entity_ids: List[str],
        n_hops: int = 2,
    ) -> Tuple[Set[str], List[dict]]:
        """
        Return all entities and triplets within ``n_hops`` of the seed entities.
        Uses node_id (ent-xxx) for matching — avoids name collisions.

        Parameters
        ----------
        seed_entity_ids : list of node_id strings (ent-xxx)
        n_hops : hop depth

        Returns
        -------
        subgraph_entity_ids : set of node_ids within the subgraph
        subgraph_triplets : list of dicts with keys
            (key, head, relation, tail, head_id, tail_id)
        """
        if not seed_entity_ids:
            return set(), []
        ids = list(seed_entity_ids)
        # Step 1: Find all entity node_ids within N hops of seeds
        entity_cypher = f"""
            MATCH (seed:Entity)
            WHERE seed.node_id IN $seed_ids
            MATCH (seed)-[:RELATION*0..{int(n_hops)}]-(n:Entity)
            RETURN COLLECT(DISTINCT n.node_id) AS subgraph_ids
        """
        entity_rows = await self._run(entity_cypher, {"seed_ids": ids})
        if not entity_rows or not entity_rows[0].get("subgraph_ids"):
            return set(ids), []
        subgraph_ids = entity_rows[0]["subgraph_ids"]
        if isinstance(subgraph_ids, str):
            subgraph_ids = [subgraph_ids]
        subgraph_entity_ids = set(subgraph_ids)
        # Step 2: Get all edges between subgraph nodes using node_id
        edge_cypher = """
            MATCH (a:Entity)-[r:RELATION]->(b:Entity)
            WHERE a.node_id IN $ids AND b.node_id IN $ids
            RETURN DISTINCT r.relation_id AS key,
                   a.node_id AS head_id, b.node_id AS tail_id,
                   r.head AS head, r.relation AS relation, r.tail AS tail
            ORDER BY r.relation_id
        """
        edge_rows = await self._run(edge_cypher, {"ids": list(subgraph_entity_ids)})
        logger.info(
            f"[Neo4j] N-hop subgraph (n={n_hops}): "
            f"{len(subgraph_entity_ids)} entities, {len(edge_rows)} triplets "
            f"(from {len(seed_entity_ids)} seeds)"
        )
        return subgraph_entity_ids, edge_rows
    async def graph_stats(self) -> dict:
        """Count only adt_KAG-specific nodes and edges (Entity / RELATION)."""
        node_count = 0
        edge_count = 0
        try:
            rows = await self._run("MATCH (n:Entity) RETURN count(n) AS cnt")
            if rows:
                node_count = rows[0]["cnt"]
        except Exception as e:
            logger.warning(f"[Neo4j] Node count failed: {e}")
        try:
            rows = await self._run("MATCH ()-[r:RELATION]->() RETURN count(r) AS cnt")
            if rows:
                edge_count = rows[0]["cnt"]
        except Exception as e:
            logger.warning(f"[Neo4j] Edge count failed: {e}")
        return {"nodes": node_count, "edges": edge_count}

    async def warmup(self) -> dict:
        """Pre-open a session and run small graph queries to reduce first-query latency."""
        ping_started = time.perf_counter()
        await self._run("RETURN 1 AS ok")
        ping_seconds = round(time.perf_counter() - ping_started, 3)

        sample_started = time.perf_counter()
        rows = await self._run("MATCH (n:Entity) RETURN n.node_id AS node_id LIMIT 1")
        sample_seconds = round(time.perf_counter() - sample_started, 3)

        return {
            "ping_seconds": ping_seconds,
            "sample_query_seconds": sample_seconds,
            "sample_node_id": rows[0]["node_id"] if rows else None,
        }

    # -- Clear -------------------------------------------------------------
    async def clear_graph(self):
        """Delete only adt_KAG nodes (Entity) and their relationships."""
        logger.info("[Neo4j] Clearing adt_KAG graph (Entity + RELATION)...")
        try:
            while True:
                rows = await self._run(
                    "MATCH (n:Entity) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*) AS deleted"
                )
                deleted = int(rows[0]["deleted"]) if rows else 0
                if deleted == 0:
                    break
            logger.info("[Neo4j] adt_KAG graph cleared")
        except Exception as e:
            logger.error(f"[Neo4j] Clear error: {e}")
            raise
    # -- Close -------------------------------------------------------------
    async def close(self):
        await self._async_driver.close()
        self._driver.close()
        logger.info("AdtKagNeo4jStorage closed")
