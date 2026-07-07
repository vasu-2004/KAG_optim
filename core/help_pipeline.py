"""
core/help_pipeline.py - adt_KAG Orchestrator (Persistent Storage)

Main orchestrator that ties together the three phases using
Neo4j (graph), pgvector (embeddings), and Redis (KV) for all storage.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ingestion.incremental import run_incremental_ingestion
from ingestion.kg_construction import (
    KnowledgeGraph,
    _batch_embed,
    load_kg_from_persistent_stores,
    push_kg_to_persistent_stores,
)
from ingestion.pipeline import run_ingestion_pipeline
from models.schemas import make_entity_id
from retrieval.evidence_localization import (
    dense_passage_retrieval,
    hybrid_evidence_localization,
)
from retrieval.hypernode import (
    HyperNode,
    expand_one_hop,
    iterative_hypernode_expansion,
    prepare_expansion,
    remap_to_full_kg,
)

from core.llm_bridge import (
    embed_query_text_async,
    llm_complete,
    warm_embedding_model,
    start_llm_metrics_tracking,
    LLMMetricsAccumulator,
)
from core.metrics_report import write_ingestion_report
from core.neo4j_storage import AdtKagNeo4jStorage
from core.pg_vector_storage import AdtKagPgVectorStorage, close_shared_pg_pool
from core.opensearch_storage import AdtKagOpenSearchStorage
from core.prompts import (
    QA_CONFIDENCE_PROMPT,
    QA_EXTRACTIVE_PROMPT,
    QA_EXTRACTIVE_SYSTEM_PROMPT,
)
from core.redis_storage import AdtKagRedisStorage, close_redis
from core.config import get_kag_settings


# Identifier patterns used for lightweight query analysis (boost exact-ID terms
# in the lexical arm). Kept broad/domain-agnostic — matches "code-like" tokens.
_QUERY_ID_PATTERNS = [
    re.compile(r"\b[A-Z]{2,4}\d{2}[A-Z]{2}\d{3}\b"),   # e.g. CEN21LA070, DCA09FA065
    re.compile(r"\bN\d{1,5}[A-Z]{0,2}\b"),             # US aircraft registration
    re.compile(r"\b[A-Z]-[A-Z]{3,4}\b"),               # ICAO-style registration
]


def analyze_query(question: str) -> List[str]:
    """Extract exact identifier terms (accident numbers, registrations, flight
    numbers) from a query so the lexical arm can boost exact matches. Returns a
    de-duplicated list; empty when none are found."""
    terms: List[str] = []
    for pat in _QUERY_ID_PATTERNS:
        for m in pat.finditer(question):
            tok = m.group(0)
            if tok not in terms:
                terms.append(tok)
    # Flight-number style: "flight 2294", "SWA 2294"
    for m in re.finditer(r"\bflight\s+([A-Z]{0,3}\s?\d{2,5})\b", question, re.IGNORECASE):
        tok = m.group(1).strip()
        if tok and tok not in terms:
            terms.append(tok)
    return terms


logger = logging.getLogger("adt_KAG")


def _format_llm_metrics(acc: Optional[LLMMetricsAccumulator]) -> dict:
    """Serialize an LLMMetricsAccumulator to a plain dict for the stats response."""
    if acc is None:
        return {}
    total_cost = round(acc.cost_usd + acc.embedding_cost_usd, 6)
    return {
        "llm_calls": acc.llm_calls,
        "input_tokens": acc.input_tokens,
        "output_tokens": acc.output_tokens,
        "llm_cost_usd": round(acc.cost_usd, 6),
        "embedding_texts": acc.embedding_texts,
        "embedding_tokens": acc.embedding_tokens,
        "embedding_cost_usd": round(acc.embedding_cost_usd, 6),
        "total_cost_usd": total_cost,
    }


QA_CONFIDENCE_SYSTEM_PROMPT = (
    "You are the adt_KAG knowledge assistant - a precision QA engine that synthesizes "
    "graph edges and text passages into exhaustive, evidence-grounded answers. "
    "For factual questions: trace multi-hop edge chains, pull details from every relevant passage, "
    "synthesize across document sections, and cite edges in edges_used. "
    "For pure conversational messages (greetings, thanks, identity): reply naturally. "
    "Always output ONLY valid JSON: {\"answer\": \"...\", \"confidence\": <float>, \"edges_used\": [...]}. "
    "Never default confidence to 1.0 - use the calibration rubric honestly."
)


def _parse_confidence_response(raw: str) -> Tuple[str, float, List[int]]:
    """Parse an LLM JSON response into answer, confidence, and cited edge ids."""
    text = raw.strip()
    logger.debug("Raw confidence response (first 500 chars): %s", text[:500])

    if "```" in text:
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```", "", text)
        text = text.strip()

    match = re.search(r'\{\s*"answer"\s*:', text, re.DOTALL)
    if match:
        start = match.start()
        depth = 0
        for index in range(start, len(text)):
            if text[index] == "{":
                depth += 1
            elif text[index] == "}":
                depth -= 1
                if depth == 0:
                    text = text[start:index + 1]
                    break

    try:
        data = json.loads(text)
        answer = str(data.get("answer", raw)).strip()
        confidence = float(data.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
        edges_used = data.get("edges_used", [])
        if not isinstance(edges_used, list):
            edges_used = []
        edges_used = [int(edge) for edge in edges_used if isinstance(edge, (int, float))]
        logger.info("Parsed confidence=%.3f, edges_used=%s from LLM response", confidence, edges_used)
        return answer, confidence, edges_used
    except (json.JSONDecodeError, ValueError, TypeError):
        conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', raw)
        if conf_match:
            try:
                confidence = max(0.0, min(1.0, float(conf_match.group(1))))
                logger.info("Extracted confidence=%.3f via regex fallback", confidence)
                ans_match = re.search(r'"answer"\s*:\s*"((?:[^"\\]|\\.)*)"', raw, re.DOTALL)
                answer = ans_match.group(1) if ans_match else raw.strip()
                edges_match = re.search(r'"edges_used"\s*:\s*\[([^\]]*)\]', raw)
                edges_used: List[int] = []
                if edges_match:
                    edges_used = [
                        int(part.strip())
                        for part in edges_match.group(1).split(",")
                        if part.strip().isdigit()
                    ]
                return answer, confidence, edges_used
            except ValueError:
                pass

        logger.warning("Failed to parse confidence JSON from LLM - raw response: %s", raw[:300])
        return raw.strip(), 0.0, []


@dataclass
class AdtKagHyperConfig:
    """adt_KAG framework hyperparameters."""

    N: int = 2
    n: int = 3
    k: int = 50
    M: int = 4
    L: int = 5
    chunk_max_tokens: int = 1200
    chunk_overlap_tokens: int = 100
    embedding_batch_size: int = 256

    @classmethod
    def from_env(cls) -> "AdtKagHyperConfig":
        cfg = get_kag_settings()
        return cls(
            N=int(cfg.adt_kag_expansion_hops),
            n=int(cfg.adt_kag_initial_triple_size),
            k=int(cfg.adt_kag_beam_size),
            M=int(cfg.adt_kag_logical_quota),
            L=int(cfg.effective_naive_chunks),
            chunk_max_tokens=int(cfg.chunk_max_tokens),
            chunk_overlap_tokens=int(cfg.chunk_overlap_tokens),
            embedding_batch_size=int(cfg.embedding_batch_size),
        )


class AdtKagPipeline:
    """adt_KAG orchestrator using persistent stores only."""

    def __init__(self, config: Optional[AdtKagHyperConfig] = None):
        self.config = config or AdtKagHyperConfig.from_env()
        self.kg: Optional[KnowledgeGraph] = None
        self._documents: List[Dict[str, str]] = []
        self._last_query_trace: Optional[Dict[str, Any]] = None

        self.neo4j = AdtKagNeo4jStorage()
        self.triplet_vdb = AdtKagPgVectorStorage(namespace="triplets")
        self.passage_vdb = AdtKagPgVectorStorage(namespace="passages")
        self.entity_vdb = AdtKagPgVectorStorage(namespace="entities")
        self.redis_store = AdtKagRedisStorage()
        self.opensearch = AdtKagOpenSearchStorage()  # optional lexical/BM25 arm
        self._settings = get_kag_settings()

        self._embedding_model_ready = False
        self._embedding_warmup_task: Optional[asyncio.Task] = None
        try:
            loop = asyncio.get_running_loop()
            self._embedding_warmup_task = loop.create_task(warm_embedding_model())
            logger.info("Started background embedding warm-up task")
        except RuntimeError:
            pass

        logger.info(
            "adt_KAG Pipeline initialized (persistent): N=%s, n=%s, k=%s, M=%s, naive_chunks=%s",
            self.config.N,
            self.config.n,
            self.config.k,
            self.config.M,
            self.config.L,
        )

    @staticmethod
    def _empty_question_response() -> Tuple[str, Dict[str, Any]]:
        return (
            "I don't have enough information to answer this question because the question itself is missing.",
            {"error": "empty_question", "total_time_seconds": 0.0},
        )

    async def _ensure_embedding_model_ready(self) -> None:
        if self._embedding_model_ready:
            return
        task = self._embedding_warmup_task
        self._embedding_warmup_task = None
        if task is not None:
            await task
        else:
            await warm_embedding_model()
        self._embedding_model_ready = True

    async def warmup_runtime(self) -> Dict[str, Any]:
        """Warm up persistent stores so the first user query avoids connection setup cost."""
        total_started = time.perf_counter()

        async def _time_step(name: str, coro) -> Dict[str, Any]:
            step_started = time.perf_counter()
            try:
                details = await coro
                return {
                    "name": name,
                    "status": "ok",
                    "time_seconds": round(time.perf_counter() - step_started, 3),
                    "details": details,
                }
            except Exception as exc:
                return {
                    "name": name,
                    "status": "error",
                    "time_seconds": round(time.perf_counter() - step_started, 3),
                    "error": str(exc),
                }

        results = await asyncio.gather(
            _time_step("neo4j", self.neo4j.warmup()),
            _time_step("pgvector_triplets", self.triplet_vdb.warmup()),
            _time_step("pgvector_passages", self.passage_vdb.warmup()),
        )

        report = {
            "total_seconds": round(time.perf_counter() - total_started, 3),
            "stores": {item["name"]: {k: v for k, v in item.items() if k != "name"} for item in results},
        }
        logger.info("Runtime store warm-up complete: %s", report)
        return report

    @property
    def is_ready(self) -> bool:
        return self.kg is not None and (
            len(self.kg.triplets) > 0 or self.kg.stored_triplet_count > 0
        )

    async def load_from_stores(self) -> bool:
        """Load the knowledge graph from persistent stores."""
        try:
            await self._ensure_embedding_model_ready()
            self.kg = await load_kg_from_persistent_stores(
                neo4j_store=self.neo4j,
                triplet_vdb=self.triplet_vdb,
                passage_vdb=self.passage_vdb,
                redis_store=self.redis_store,
            )
            if self.kg is not None and self.kg.stored_triplet_count > 0:
                logger.info(
                    "Loaded KG from persistent stores: %s triplets, %s entities, %s passages",
                    self.kg.stored_triplet_count,
                    self.kg.stored_entity_count,
                    self.kg.stored_passage_count,
                )
                return True
            return False
        except Exception as exc:
            logger.warning("Failed to load from persistent stores: %s", exc)
            return False

    async def ingest(
        self,
        text: str,
        doc_id: Optional[str] = None,
        similarity_threshold: float = 0.95,
        chunk_max_tokens: Optional[int] = None,
        chunk_overlap_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ingest one document using baseline or incremental mode."""
        await self._ensure_embedding_model_ready()
        if not doc_id:
            doc_id = hashlib.md5(text[:200].encode()).hexdigest()[:12]

        self._documents.append({"id": doc_id, "content": text})
        logger.info("Ingesting document '%s' (%s chars)", doc_id, len(text))

        chunk_max = chunk_max_tokens if chunk_max_tokens is not None else self.config.chunk_max_tokens
        chunk_overlap = (
            chunk_overlap_tokens if chunk_overlap_tokens is not None else self.config.chunk_overlap_tokens
        )

        graph_populated = await self._is_graph_populated()
        if graph_populated:
            return await self._ingest_incremental(
                text=text,
                doc_id=doc_id,
                chunk_max_tokens=chunk_max,
                chunk_overlap_tokens=chunk_overlap,
            )

        return await self._ingest_baseline(
            text=text,
            doc_id=doc_id,
            chunk_max_tokens=chunk_max,
            chunk_overlap_tokens=chunk_overlap,
            similarity_threshold=similarity_threshold,
        )

    async def ingest_batch(
        self,
        documents: List[Dict[str, Any]],
        similarity_threshold: float = 0.95,
        chunk_max_tokens: Optional[int] = None,
        chunk_overlap_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Ingest multiple documents while preserving the old retrieval pipeline."""
        await self._ensure_embedding_model_ready()

        normalized_docs: List[Dict[str, str]] = []
        for document in documents:
            content = str(document.get("content") or "").strip()
            if not content:
                continue
            raw_id = document.get("id")
            doc_id = str(raw_id).strip() if raw_id else hashlib.md5(content[:200].encode()).hexdigest()[:12]
            normalized_docs.append({"id": doc_id, "content": content})

        if not normalized_docs:
            raise ValueError("No non-empty documents to ingest")

        chunk_max = chunk_max_tokens if chunk_max_tokens is not None else self.config.chunk_max_tokens
        chunk_overlap = (
            chunk_overlap_tokens if chunk_overlap_tokens is not None else self.config.chunk_overlap_tokens
        )

        graph_populated = await self._is_graph_populated()
        if not graph_populated:
            logger.info("[BASELINE BATCH MODE] Ingesting %s documents", len(normalized_docs))
            self._documents.extend(normalized_docs)

            started_at = time.time()
            acc = start_llm_metrics_tracking()
            self.kg = await run_ingestion_pipeline(
                documents=self._documents,
                max_token_size=chunk_max,
                overlap_token_size=chunk_overlap,
                embedding_batch_size=self.config.embedding_batch_size,
                similarity_threshold=similarity_threshold,
                enable_denoising=True,
            )
            phase1_time = time.time() - started_at

            push_started_at = time.time()
            await push_kg_to_persistent_stores(
                kg=self.kg,
                neo4j_store=self.neo4j,
                triplet_vdb=self.triplet_vdb,
                passage_vdb=self.passage_vdb,
                redis_store=self.redis_store,
                opensearch_store=self.opensearch,
            )
            await self._seed_entity_vdb()
            push_time = time.time() - push_started_at
            elapsed = time.time() - started_at

            try:
                neo4j_stats = await self.neo4j.graph_stats()
            except Exception:
                neo4j_stats = {"nodes": 0, "edges": 0}

            doc_ids = [document["id"] for document in normalized_docs]
            ingestion_metrics = write_ingestion_report(
                acc,
                mode="baseline_batch",
                doc_ids=doc_ids,
                final_nodes=len(self.kg.entities),
                final_edges=len(self.kg.triplets),
                elapsed_seconds=elapsed,
                job_label=f"baseline_batch [{', '.join(doc_ids)}]",
            )

            stats = {
                "doc_ids": doc_ids,
                "n_docs": len(normalized_docs),
                "mode": "baseline_batch",
                "elapsed_seconds": round(elapsed, 2),
                "phase1_seconds": round(phase1_time, 2),
                "push_seconds": round(push_time, 2),
                "num_passages": len(self.kg.passages),
                "num_entities": len(self.kg.entities),
                "num_triplets": len(self.kg.triplets),
                "num_triple_to_passage_entries": sum(
                    len(values) for values in self.kg.triple_to_passage_index.values()
                ),
                "neo4j": neo4j_stats,
                "llm_metrics": _format_llm_metrics(acc),
                "ingestion_metrics": ingestion_metrics,
            }
            logger.info(
                "Batch ingestion complete: %s passages, %s entities, %s triplets in %.1fs (push: %.1fs) | "
                "LLM: %d calls, %d in-tok, %d out-tok, LLM=$%.4f | "
                "%d embed-texts (%d tok), Embed=$%.6f | Total=$%.4f",
                stats["num_passages"], stats["num_entities"], stats["num_triplets"],
                elapsed, push_time,
                acc.llm_calls, acc.input_tokens, acc.output_tokens, acc.cost_usd,
                acc.embedding_texts, acc.embedding_tokens, acc.embedding_cost_usd,
                acc.cost_usd + acc.embedding_cost_usd,
            )
            self.kg = None
            return stats

        logger.info("[INCREMENTAL BATCH MODE] Ingesting %s documents sequentially", len(normalized_docs))
        started_at = time.time()
        per_document_stats = []
        for document in normalized_docs:
            per_document_stats.append(
                await self.ingest(
                    text=document["content"],
                    doc_id=document["id"],
                    similarity_threshold=similarity_threshold,
                    chunk_max_tokens=chunk_max,
                    chunk_overlap_tokens=chunk_overlap,
                )
            )

        final_stats = await self.get_stats_async()

        # Aggregate llm_metrics across all per-document stats
        total_llm: Dict[str, Any] = {
            "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_texts": 0, "embedding_tokens": 0, "embedding_cost_usd": 0.0,
            "total_cost_usd": 0.0,
        }
        for doc_stats in per_document_stats:
            for k in total_llm:
                total_llm[k] = round(total_llm[k] + doc_stats.get("llm_metrics", {}).get(k, 0), 6)

        ingestion_metrics = self._aggregate_ingestion_metrics(per_document_stats)

        return {
            "doc_ids": [document["id"] for document in normalized_docs],
            "n_docs": len(normalized_docs),
            "mode": "incremental_batch",
            "elapsed_seconds": round(time.time() - started_at, 2),
            "documents": per_document_stats,
            "graph": final_stats,
            "llm_metrics": total_llm,
            "ingestion_metrics": ingestion_metrics,
        }

    @staticmethod
    def _aggregate_ingestion_metrics(per_document_stats: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Combine per-document ``ingestion_metrics`` (incremental batch) into one
        per-document map + grand totals across every file in the batch."""
        per_document: Dict[str, Any] = {}
        totals = {
            "documents": 0, "nodes_final": 0, "edges_final": 0,
            "nodes_extracted_sum": 0, "edges_extracted_sum": 0,
            "llm_calls": 0, "embedding_calls": 0,
            "llm_input_tokens": 0, "llm_output_tokens": 0, "embedding_tokens": 0,
            "llm_cost_usd": 0.0, "embedding_cost_usd": 0.0, "total_cost_usd": 0.0,
        }
        llm_models, embed_models = set(), set()
        for doc_stats in per_document_stats:
            im = doc_stats.get("ingestion_metrics") or {}
            per_document.update(im.get("per_document", {}))
            t = im.get("totals", {})
            for k in totals:
                totals[k] = round(totals[k] + t.get(k, 0), 6) if isinstance(totals[k], float) else totals[k] + t.get(k, 0)
            models = im.get("models", {})
            llm_models.update(models.get("llm_models_used", []))
            embed_models.update(models.get("embedding_models_used", []))
        totals["documents"] = len(per_document_stats)
        return {
            "mode": "incremental_batch",
            "models": {
                "llm_models_used": sorted(llm_models),
                "embedding_models_used": sorted(embed_models),
            },
            "per_document": per_document,
            "totals": totals,
        }

    async def _is_graph_populated(self) -> bool:
        try:
            stats = await self.neo4j.graph_stats()
            return stats.get("nodes", 0) > 0
        except Exception:
            pass

        try:
            return await self.entity_vdb.count() > 0
        except Exception:
            return False

    async def _seed_entity_vdb(self) -> None:
        if self.kg is None or not self.kg.entities:
            return

        entities = sorted(self.kg.entities)
        texts = []
        for entity in entities:
            description = self.kg.entity_descriptions.get(entity, "")
            first_description = description.split("<SEP>")[0].strip() if description else ""
            entity_type = self.kg.entity_types.get(entity, "")
            if first_description:
                texts.append(f"{entity} ({entity_type}): {first_description}")
            else:
                texts.append(f"{entity} ({entity_type})")

        logger.info("Seeding entity_vdb with %s entity description embeddings...", len(entities))
        embeddings = await _batch_embed(texts, self.config.embedding_batch_size)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms < 1e-10, 1.0, norms)
        embeddings = embeddings / norms

        ids = [
            self.kg.entity_name_to_id.get(
                entity,
                make_entity_id(entity, "", entity_type=self.kg.entity_types.get(entity, "")),
            )
            for entity in entities
        ]
        metadata = [
            {"surface_form": entity, "type": self.kg.entity_types.get(entity, "")}
            for entity in entities
        ]
        await self.entity_vdb.upsert_embeddings(ids, texts, embeddings, metadata)
        logger.info("Entity VDB seeded: %s entities", len(entities))

    async def _ingest_incremental(
        self,
        text: str,
        doc_id: str,
        chunk_max_tokens: int,
        chunk_overlap_tokens: int,
    ) -> Dict[str, Any]:
        logger.info("[INCREMENTAL MODE] Ingesting document '%s'", doc_id)
        started_at = time.time()

        acc = start_llm_metrics_tracking()

        existing_entity_map: Dict[str, str] = {}
        try:
            metadata = self.redis_store.get_all_meta()
            stored_map = metadata.get("entity_name_to_id", {})
            if stored_map:
                existing_entity_map = stored_map
            else:
                entities = await self.neo4j.get_all_entities()
                for entity in entities:
                    existing_entity_map[entity] = make_entity_id(entity, "")
        except Exception as exc:
            logger.warning("Could not fetch existing entities: %s", exc)

        stats, _ = await run_incremental_ingestion(
            text=text,
            doc_id=doc_id,
            neo4j_store=self.neo4j,
            triplet_vdb=self.triplet_vdb,
            passage_vdb=self.passage_vdb,
            entity_vdb=self.entity_vdb,
            redis_store=self.redis_store,
            existing_entity_map=existing_entity_map,
            max_token_size=chunk_max_tokens,
            overlap_token_size=chunk_overlap_tokens,
            embedding_batch_size=self.config.embedding_batch_size,
        )

        self.kg = None
        elapsed_inc = time.time() - started_at
        stats["elapsed_seconds"] = round(elapsed_inc, 2)
        stats["llm_metrics"] = _format_llm_metrics(acc)
        _inc_nodes = stats.get("new_entities", stats.get("num_entities_in_doc"))
        _inc_edges = stats.get("new_triplets", stats.get("num_triplets"))
        stats["ingestion_metrics"] = write_ingestion_report(
            acc,
            mode="incremental",
            doc_ids=[doc_id],
            final_nodes=_inc_nodes,
            final_edges=_inc_edges,
            elapsed_seconds=elapsed_inc,
            job_label=f"incremental [{doc_id}]",
        )
        logger.info(
            "[INCREMENTAL] doc='%s' | LLM: %d calls, %d in-tok, %d out-tok, LLM=$%.4f | "
            "%d embed-texts (%d tok), Embed=$%.6f | Total=$%.4f",
            doc_id,
            acc.llm_calls, acc.input_tokens, acc.output_tokens, acc.cost_usd,
            acc.embedding_texts, acc.embedding_tokens, acc.embedding_cost_usd,
            acc.cost_usd + acc.embedding_cost_usd,
        )
        return stats

    async def _ingest_baseline(
        self,
        text: str,
        doc_id: str,
        chunk_max_tokens: int,
        chunk_overlap_tokens: int,
        similarity_threshold: float = 0.95,
    ) -> Dict[str, Any]:
        logger.info("[BASELINE MODE] Ingesting document '%s'", doc_id)
        started_at = time.time()

        acc = start_llm_metrics_tracking()
        self.kg = await run_ingestion_pipeline(
            documents=self._documents,
            max_token_size=chunk_max_tokens,
            overlap_token_size=chunk_overlap_tokens,
            embedding_batch_size=self.config.embedding_batch_size,
            similarity_threshold=similarity_threshold,
            enable_denoising=True,
        )
        phase1_time = time.time() - started_at

        push_started_at = time.time()
        await push_kg_to_persistent_stores(
            kg=self.kg,
            neo4j_store=self.neo4j,
            triplet_vdb=self.triplet_vdb,
            passage_vdb=self.passage_vdb,
            redis_store=self.redis_store,
            opensearch_store=self.opensearch,
        )
        await self._seed_entity_vdb()
        push_time = time.time() - push_started_at
        elapsed = time.time() - started_at

        try:
            neo4j_stats = await self.neo4j.graph_stats()
        except Exception:
            neo4j_stats = {"nodes": 0, "edges": 0}

        ingestion_metrics = write_ingestion_report(
            acc,
            mode="baseline",
            doc_ids=[doc_id],
            final_nodes=len(self.kg.entities),
            final_edges=len(self.kg.triplets),
            elapsed_seconds=elapsed,
            job_label=f"baseline [{doc_id}]",
        )

        stats = {
            "doc_id": doc_id,
            "mode": "baseline",
            "elapsed_seconds": round(elapsed, 2),
            "phase1_seconds": round(phase1_time, 2),
            "push_seconds": round(push_time, 2),
            "num_passages": len(self.kg.passages),
            "num_entities": len(self.kg.entities),
            "num_triplets": len(self.kg.triplets),
            "num_triple_to_passage_entries": sum(
                len(values) for values in self.kg.triple_to_passage_index.values()
            ),
            "neo4j": neo4j_stats,
            "llm_metrics": _format_llm_metrics(acc),
            "ingestion_metrics": ingestion_metrics,
        }
        logger.info(
            "Ingestion complete: %s passages, %s entities, %s triplets in %.1fs (push: %.1fs) | "
            "LLM: %d calls, %d in-tok, %d out-tok, LLM=$%.4f | "
            "%d embed-texts (%d tok), Embed=$%.6f | Total=$%.4f",
            stats["num_passages"], stats["num_entities"], stats["num_triplets"],
            elapsed, push_time,
            acc.llm_calls, acc.input_tokens, acc.output_tokens, acc.cost_usd,
            acc.embedding_texts, acc.embedding_tokens, acc.embedding_cost_usd,
            acc.cost_usd + acc.embedding_cost_usd,
        )
        self.kg = None
        return stats

    async def query(
        self,
        question: str,
        N: Optional[int] = None,
        n: Optional[int] = None,
        k: Optional[int] = None,
        M: Optional[int] = None,
        L: Optional[int] = None,
        retrieval_mode: str = "hybrid",
    ) -> Tuple[str, Dict[str, Any]]:
        """Run the full old adt_KAG retrieval pipeline."""
        if not question or not question.strip():
            return self._empty_question_response()

        expansion_hops = N if N is not None else self.config.N
        beam_seeds = n if n is not None else self.config.n
        beam_size = k if k is not None else self.config.k
        logical_quota = M if M is not None else self.config.M
        dense_quota = L if L is not None else self.config.L

        documents_available = self.is_ready
        if not self.is_ready:
            documents_available = await self.load_from_stores()

        trace: Dict[str, Any] = {
            "query": question,
            "config": {
                "N": expansion_hops,
                "n": beam_seeds,
                "k": beam_size,
                "M": logical_quota,
                "L": dense_quota,
                "naive_chunks": dense_quota,
                "retrieval_mode": retrieval_mode,
            },
        }
        started_at = time.time()

        if not documents_available:
            answer, confidence, edges_used = await self._generate_confidence_answer(
                question,
                "",
                documents_available=False,
            )
            total_time = time.time() - started_at
            trace["phase2"] = {
                "time_seconds": 0.0,
                "num_final_hypernodes": 0,
                "seed_entities": [],
                "path_entities": [],
                "path_edges": [],
                "iteration_history": [],
                "reasoning_paths": [],
            }
            trace["phase3"] = {
                "time_seconds": 0.0,
                "retrieval_mode": retrieval_mode,
                "passages": [],
            }
            trace["generation"] = {
                "time_seconds": round(time.time() - started_at, 3),
                "context_length": 0,
                "confidence": round(confidence, 4),
                "documents_available": False,
            }
            trace["numbered_edges"] = []
            trace["edges_used"] = edges_used
            trace["total_time_seconds"] = round(total_time, 3)
            self._last_query_trace = trace
            return answer, trace

        await self._ensure_embedding_model_ready()
        logger.info("Query: '%s'", question)
        query_embedding = await embed_query_text_async(question)

        phase2_started_at = time.time()
        phase2_coro = iterative_hypernode_expansion(
            query=question,
            kg=self.kg,
            N=expansion_hops,
            n=beam_seeds,
            k=beam_size,
            embedding_batch_size=self.config.embedding_batch_size,
            neo4j_store=self.neo4j,
            triplet_vdb=self.triplet_vdb,
            query_embedding=query_embedding,
        )

        if retrieval_mode != "graph_only":
            dense_task = asyncio.create_task(
                dense_passage_retrieval(
                    query=question,
                    kg=self.kg,
                    top_k=dense_quota + logical_quota,
                    query_embedding=query_embedding,
                    passage_vdb=self.passage_vdb,
                )
            )
        else:
            dense_task = None

        H_final, iteration_history, phase3_query_embedding, local_triplets = await phase2_coro
        phase2_time = time.time() - phase2_started_at

        seed_entity_ids = set()
        path_entity_ids = set()
        path_edge_ids = set()
        if H_final:
            for hypernode in H_final[:beam_seeds]:
                for triplet in hypernode.get_triplets(local_triplets):
                    if triplet.head_id:
                        seed_entity_ids.add(triplet.head_id)
                    if triplet.tail_id:
                        seed_entity_ids.add(triplet.tail_id)
            for hypernode in H_final:
                for triplet in hypernode.get_triplets(local_triplets):
                    if triplet.head_id:
                        path_entity_ids.add(triplet.head_id)
                    if triplet.tail_id:
                        path_entity_ids.add(triplet.tail_id)
                    if triplet.head_id and triplet.tail_id:
                        path_edge_ids.add((triplet.head_id, triplet.tail_id))

        trace["phase2"] = {
            "time_seconds": round(phase2_time, 3),
            "num_final_hypernodes": len(H_final),
            "seed_entities": list(seed_entity_ids),
            "path_entities": list(path_entity_ids),
            "path_edges": list(path_edge_ids),
            "iteration_history": iteration_history,
            "reasoning_paths": self._extract_reasoning_paths(H_final, local_triplets),
        }

        phase3_started_at = time.time()
        if retrieval_mode == "graph_only":
            context_passages = []
            logger.info("Retrieval mode=graph_only - skipping Phase III")
        else:
            precomputed_dense = await dense_task
            context_passages = await hybrid_evidence_localization(
                query=question,
                H_final=H_final,
                kg=self.kg,
                M=logical_quota,
                L=dense_quota,
                query_embedding=phase3_query_embedding,
                precomputed_dense=precomputed_dense,
                local_triplets=local_triplets,
                passage_vdb=self.passage_vdb,
                redis_store=self.redis_store,
                opensearch_store=self.opensearch,
                boost_terms=analyze_query(question),
                lexical_pool=int(self._settings.lexical_candidate_pool),
                dense_pool=int(self._settings.dense_candidate_pool),
                rrf_k=int(self._settings.rrf_k),
            )
        phase3_time = time.time() - phase3_started_at
        trace["phase3"] = {
            "time_seconds": round(phase3_time, 3),
            "retrieval_mode": retrieval_mode,
            "passages": [
                {
                    "passage_id": passage.passage_id,
                    "score": round(passage.score, 4),
                    "source": passage.source,
                    "content_preview": passage.content[:200] + "..." if len(passage.content) > 200 else passage.content,
                }
                for passage in context_passages
            ],
        }

        generation_started_at = time.time()
        context_text, numbered_edges = self._build_qa_context(
            H_final,
            context_passages,
            local_triplets=local_triplets,
        )
        answer, confidence, edges_used = await self._generate_confidence_answer(
            question,
            context_text,
            documents_available=True,
        )
        generation_time = time.time() - generation_started_at
        total_time = time.time() - started_at

        trace["generation"] = {
            "time_seconds": round(generation_time, 3),
            "context_length": len(context_text),
            "confidence": round(confidence, 4),
            "documents_available": True,
        }
        trace["numbered_edges"] = numbered_edges
        trace["edges_used"] = edges_used
        trace["total_time_seconds"] = round(total_time, 3)
        self._last_query_trace = trace

        logger.info(
            "Query complete in %.2fs (Phase II: %.2fs, Phase III: %.2fs, Gen: %.2fs)",
            total_time,
            phase2_time,
            phase3_time,
            generation_time,
        )
        return answer, trace

    def _build_qa_context(
        self,
        H_final: List[HyperNode],
        context_passages: list,
        local_triplets: Optional[list] = None,
    ) -> Tuple[str, List[dict]]:
        """Build combined context text from HyperNodes and passages for QA."""
        hfinal_lines: List[str] = []
        numbered_edges: List[dict] = []
        triplet_list = local_triplets if local_triplets is not None else (self.kg.triplets if self.kg else [])

        if H_final and triplet_list:
            hfinal_lines.append("[Structured Knowledge from HyperNode Expansion (H_final)]")
            seen = set()
            edge_num = 1
            for hypernode in H_final:
                for triplet in hypernode.get_triplets(triplet_list):
                    triplet_str = f"{triplet.head} -> {triplet.relation} -> {triplet.tail}"
                    if triplet_str in seen:
                        continue
                    seen.add(triplet_str)
                    hfinal_lines.append(f"  [E{edge_num}] {triplet_str}")
                    numbered_edges.append(
                        {
                            "edge_num": edge_num,
                            "head": triplet.head,
                            "relation": triplet.relation,
                            "tail": triplet.tail,
                            "head_id": triplet.head_id or "",
                            "tail_id": triplet.tail_id or "",
                        }
                    )
                    edge_num += 1

        passage_text = "\n\n".join(
            f"[Passage {index + 1} ({passage.source})] {passage.content}"
            for index, passage in enumerate(context_passages)
        )

        parts: List[str] = []
        if hfinal_lines:
            parts.append("\n".join(hfinal_lines))
        if passage_text.strip():
            parts.append(passage_text)
        return "\n\n".join(parts), numbered_edges

    async def _generate_confidence_answer(
        self,
        question: str,
        context_text: str,
        *,
        documents_available: bool,
    ) -> Tuple[str, float, List[int]]:
        document_status = (
            "Documents are available. Use retrieved graph edges and passages when they answer the question."
            if documents_available
            else "No documents have been ingested yet. Only answer directly if the question is conversational; otherwise say that no ingested documents are available."
        )
        rendered_context = (
            context_text.strip()
            or "[No structured knowledge edges or passages were retrieved for this question.]"
        )
        # Answer style: "extractive" (terse, faithful — best under an LLM judge for
        # short factual questions) or "rich" (verbose markdown synthesis).
        style = str(getattr(self._settings, "adt_kag_answer_style", "extractive")).lower()
        if style == "extractive":
            prompt_template = QA_EXTRACTIVE_PROMPT
            system_prompt = QA_EXTRACTIVE_SYSTEM_PROMPT
        else:
            prompt_template = QA_CONFIDENCE_PROMPT
            system_prompt = QA_CONFIDENCE_SYSTEM_PROMPT
        prompt = prompt_template.format(
            context=rendered_context,
            question=question,
            document_status=document_status,
        )
        raw_response = await llm_complete(
            prompt=prompt,
            system_prompt=system_prompt,
        )
        return _parse_confidence_response(raw_response)

    async def query_progressive(
        self,
        question: str,
        confidence_threshold: float = 0.85,
        max_hops: int = 10,
        n: Optional[int] = None,
        k: Optional[int] = None,
        M: Optional[int] = None,
        L: Optional[int] = None,
        on_event: Optional[Callable] = None,
        retrieval_mode: str = "hybrid",
    ) -> Tuple[str, Dict[str, Any]]:
        """Progressive multi-hop retrieval with early exit on confidence."""
        if not question or not question.strip():
            if on_event is not None:
                await on_event({"event": "error", "message": "Question is empty"})
            return self._empty_question_response()

        beam_seeds = n if n is not None else self.config.n
        beam_size = k if k is not None else self.config.k
        logical_quota = M if M is not None else self.config.M
        dense_quota = L if L is not None else self.config.L
        max_hops = max(1, min(max_hops, 10))

        documents_available = self.is_ready
        if not self.is_ready:
            documents_available = await self.load_from_stores()

        if not documents_available:
            started_at = time.time()
            answer, confidence, edges_used = await self._generate_confidence_answer(
                question,
                "",
                documents_available=False,
            )
            total_time = round(time.time() - started_at, 3)
            trace = {
                "query": question,
                "mode": "progressive",
                "config": {
                    "confidence_threshold": confidence_threshold,
                    "max_hops": max_hops,
                    "n": beam_seeds,
                    "k": beam_size,
                    "M": logical_quota,
                    "L": dense_quota,
                    "naive_chunks": dense_quota,
                    "retrieval_mode": retrieval_mode,
                },
                "device": {"device": "cpu"},
                "winning_hop": {
                    "hop": 0,
                    "confidence": round(confidence, 4),
                    "met_threshold": confidence >= confidence_threshold,
                    "time_seconds": total_time,
                },
                "hop_results": [
                    {
                        "hop": 0,
                        "status": "done",
                        "confidence": round(confidence, 4),
                        "time_seconds": total_time,
                        "answer_preview": answer[:200],
                        "iteration_history": [],
                        "phase3_passages": [],
                    }
                ],
                "hops_completed": 0,
                "timing": {},
                "phase2": {
                    "num_final_hypernodes": 0,
                    "seed_entities": [],
                    "path_entities": [],
                    "path_edges": [],
                    "iteration_history": [],
                    "reasoning_paths": [],
                    "numbered_edges": [],
                    "edges_used": edges_used,
                },
                "phase3": {"passages": []},
                "generation": {
                    "context_length": 0,
                    "confidence": round(confidence, 4),
                    "documents_available": False,
                },
                "total_time_seconds": total_time,
            }
            self._last_query_trace = trace
            if on_event is not None:
                await on_event(
                    {
                        "event": "winner" if confidence >= confidence_threshold else "done",
                        "best_hop": 0,
                        "confidence": round(confidence, 4),
                        "answer": answer,
                        "met_threshold": confidence >= confidence_threshold,
                        "total_time_seconds": total_time,
                        "hop_results": trace["hop_results"],
                    }
                )
            return answer, trace

        logger.info(
            "Progressive query: '%s' - max_hops=%s, threshold=%s, device=cpu",
            question,
            max_hops,
            confidence_threshold,
        )
        query_started_at = time.time()
        await self._ensure_embedding_model_ready()
        started_at = time.time()

        async def _emit(event: dict) -> None:
            if on_event is None:
                return
            try:
                await on_event(event)
            except Exception:
                pass

        await _emit(
            {
                "event": "setup",
                "status": "started",
                "max_hops": max_hops,
                "confidence_threshold": confidence_threshold,
            }
        )

        ctx = await prepare_expansion(
            query=question,
            kg=self.kg,
            n=beam_seeds,
            k=beam_size,
            max_hops=max_hops,
            embedding_batch_size=self.config.embedding_batch_size,
            neo4j_store=self.neo4j,
            triplet_vdb=self.triplet_vdb,
        )
        if ctx is None:
            await _emit({"event": "error", "message": "Setup failed - falling back to standard query"})
            return await self.query(question, n=beam_seeds, k=beam_size, M=logical_quota, L=dense_quota)

        await _emit(
            {
                "event": "setup",
                "status": "complete",
                "seed_count": len(ctx.H_current),
                "subgraph_triplets": len(ctx.local_triplets),
                "setup_timing": ctx.setup_timing,
            }
        )

        precomputed_dense: Optional[list] = None
        dense_task: Optional[asyncio.Task] = None
        if retrieval_mode != "graph_only":
            dense_task = asyncio.create_task(
                dense_passage_retrieval(
                    query=question,
                    kg=self.kg,
                    top_k=dense_quota + logical_quota,
                    query_embedding=ctx.v_q,
                    passage_vdb=self.passage_vdb,
                )
            )

        max_concurrent_scoring = int(get_kag_settings().max_concurrent_hop_scoring)
        scoring_semaphore = asyncio.Semaphore(max_concurrent_scoring)
        winner_event = asyncio.Event()
        hop_results: Dict[int, Dict[str, Any]] = {}
        scoring_tasks: List[asyncio.Task] = []

        async def _score_hop(
            hop_num: int,
            H_snapshot: List[HyperNode],
            history_snapshot: List[dict],
        ) -> None:
            nonlocal precomputed_dense
            async with scoring_semaphore:
                hop_started_at = time.time()
                try:
                    if winner_event.is_set():
                        return

                    if precomputed_dense is None and dense_task is not None:
                        precomputed_dense = await dense_task

                    H_remapped = remap_to_full_kg(H_snapshot, ctx.local_triplets, self.kg)

                    if retrieval_mode == "graph_only":
                        context_passages = []
                    else:
                        context_passages = await hybrid_evidence_localization(
                            query=question,
                            H_final=H_remapped,
                            kg=self.kg,
                            M=logical_quota,
                            L=dense_quota,
                            query_embedding=ctx.v_q,
                            precomputed_dense=precomputed_dense,
                            local_triplets=ctx.local_triplets,
                            passage_vdb=self.passage_vdb,
                            redis_store=self.redis_store,
                            opensearch_store=self.opensearch,
                            boost_terms=analyze_query(question),
                            lexical_pool=int(self._settings.lexical_candidate_pool),
                            dense_pool=int(self._settings.dense_candidate_pool),
                            rrf_k=int(self._settings.rrf_k),
                        )

                    if winner_event.is_set():
                        return

                    context_text, numbered_edges = self._build_qa_context(
                        H_remapped,
                        context_passages,
                        local_triplets=ctx.local_triplets,
                    )
                    if winner_event.is_set():
                        return

                    answer_text, confidence, edges_used = await self._generate_confidence_answer(
                        question,
                        context_text,
                        documents_available=True,
                    )
                    elapsed = round(time.time() - hop_started_at, 3)

                    seed_entities = set()
                    path_entities = set()
                    path_edges = set()
                    triplet_list = ctx.local_triplets if ctx.local_triplets else (self.kg.triplets if self.kg else [])
                    if H_remapped and triplet_list:
                        for hypernode in H_remapped[:beam_seeds]:
                            for triplet in hypernode.get_triplets(triplet_list):
                                if triplet.head_id:
                                    seed_entities.add(triplet.head_id)
                                if triplet.tail_id:
                                    seed_entities.add(triplet.tail_id)
                        for hypernode in H_remapped:
                            for triplet in hypernode.get_triplets(triplet_list):
                                if triplet.head_id:
                                    path_entities.add(triplet.head_id)
                                if triplet.tail_id:
                                    path_entities.add(triplet.tail_id)
                                if triplet.head_id and triplet.tail_id:
                                    path_edges.add((triplet.head_id, triplet.tail_id))

                    hop_results[hop_num] = {
                        "answer": answer_text,
                        "confidence": confidence,
                        "passages": context_passages,
                        "H_final": H_remapped,
                        "context_length": len(context_text),
                        "iteration_history": history_snapshot,
                        "time_seconds": elapsed,
                        "status": "done",
                        "trace": {
                            "phase2": {
                                "num_final_hypernodes": len(H_remapped),
                                "seed_entities": list(seed_entities),
                                "path_entities": list(path_entities),
                                "path_edges": list(path_edges),
                                "iteration_history": history_snapshot,
                                "reasoning_paths": self._extract_reasoning_paths(H_remapped, ctx.local_triplets),
                                "numbered_edges": numbered_edges,
                                "edges_used": edges_used,
                            },
                            "phase3": {
                                "passages": [
                                    {
                                        "passage_id": passage.passage_id,
                                        "score": round(passage.score, 4),
                                        "source": passage.source,
                                        "content_preview": passage.content[:200] + "..."
                                        if len(passage.content) > 200
                                        else passage.content,
                                    }
                                    for passage in context_passages
                                ]
                            },
                            "context_length": len(context_text),
                        },
                    }
                    logger.info("Hop-%s: confidence=%.3f, time=%.2fs", hop_num, confidence, elapsed)
                    await _emit(
                        {
                            "event": "hop_result",
                            "hop": hop_num,
                            "confidence": round(confidence, 4),
                            "answer_preview": answer_text[:200],
                            "time_seconds": elapsed,
                        }
                    )

                    if confidence >= confidence_threshold and not winner_event.is_set():
                        logger.info(
                            "Hop-%s meets threshold (%.3f >= %s) -> early exit",
                            hop_num,
                            confidence,
                            confidence_threshold,
                        )
                        winner_event.set()
                except asyncio.CancelledError:
                    hop_results.setdefault(hop_num, {"status": "cancelled", "confidence": 0.0, "answer": ""})
                except Exception as exc:
                    logger.error("Scoring hop %s error: %s", hop_num, exc)
                    hop_results.setdefault(
                        hop_num,
                        {"status": "error", "confidence": 0.0, "answer": "", "error": str(exc)},
                    )

        last_hop = 1
        first_hop_scoring_start_seconds = round(time.time() - query_started_at, 3)
        await _emit(
            {
                "event": "hop_start",
                "hop": 1,
                "phase": "scoring",
                "time_since_query_start_seconds": first_hop_scoring_start_seconds,
            }
        )
        first_task = asyncio.create_task(_score_hop(1, list(ctx.H_current), list(ctx.iteration_history)))
        scoring_tasks.append(first_task)

        async def _expand_remaining() -> None:
            nonlocal last_hop
            for hop in range(2, max_hops + 1):
                if winner_event.is_set():
                    return
                await _emit({"event": "hop_start", "hop": hop, "phase": "expanding"})
                try:
                    had_candidates = await expand_one_hop(ctx, hop)
                except asyncio.CancelledError:
                    return
                if not had_candidates:
                    await _emit({"event": "hop_no_candidates", "hop": hop})
                    return
                if winner_event.is_set():
                    return
                last_hop = hop
                await _emit({"event": "hop_start", "hop": hop, "phase": "scoring"})
                scoring_tasks.append(
                    asyncio.create_task(_score_hop(hop, list(ctx.H_current), list(ctx.iteration_history)))
                )

        exp_task: Optional[asyncio.Task] = None
        if max_hops > 1:
            exp_task = asyncio.create_task(_expand_remaining())
            winner_waiter = asyncio.create_task(winner_event.wait())
            try:
                done, _ = await asyncio.wait({exp_task, winner_waiter}, return_when=asyncio.FIRST_COMPLETED)
            except Exception:
                done = set()
            if winner_waiter in done:
                logger.info("Winner found - cancelling ongoing expansion")
                exp_task.cancel()
                try:
                    await exp_task
                except (asyncio.CancelledError, Exception):
                    pass
            else:
                try:
                    winner_waiter.cancel()
                    await asyncio.wait_for(asyncio.shield(winner_waiter), timeout=0)
                except Exception:
                    pass
                try:
                    await exp_task
                except (asyncio.CancelledError, Exception):
                    pass

        if winner_event.is_set():
            for task in scoring_tasks:
                if not task.done():
                    task.cancel()

        if scoring_tasks:
            await asyncio.gather(*scoring_tasks, return_exceptions=True)

        total_time = time.time() - started_at

        best_hop = None
        best_confidence = -1.0
        for hop, info in hop_results.items():
            confidence = info.get("confidence", 0.0)
            if info.get("status") == "done" and confidence > best_confidence:
                best_confidence = confidence
                best_hop = hop

        if best_hop is None:
            answer = "All hops failed to produce an answer. Please try again."
            trace: Dict[str, Any] = {"error": "all_hops_failed"}
        else:
            winner = hop_results[best_hop]
            answer = winner["answer"]
            met_threshold = best_confidence >= confidence_threshold
            trace = {
                "query": question,
                "mode": "progressive",
                "config": {
                    "confidence_threshold": confidence_threshold,
                    "max_hops": max_hops,
                    "n": beam_seeds,
                    "k": beam_size,
                    "M": logical_quota,
                    "L": dense_quota,
                    "naive_chunks": dense_quota,
                    "retrieval_mode": retrieval_mode,
                },
                "device": {"device": "cpu"},
                "winning_hop": {
                    "hop": best_hop,
                    "confidence": round(best_confidence, 4),
                    "met_threshold": met_threshold,
                    "time_seconds": winner.get("time_seconds", 0),
                },
                "hop_results": [
                    {
                        "hop": hop,
                        "status": result.get("status", "unknown"),
                        "confidence": round(result.get("confidence", 0), 4),
                        "time_seconds": result.get("time_seconds", 0),
                        "answer_preview": (result.get("answer") or "")[:200],
                        "iteration_history": result.get("iteration_history", []),
                        "phase3_passages": [
                            {
                                "passage_id": passage.passage_id,
                                "score": round(passage.score, 4),
                                "source": passage.source,
                                "content_preview": passage.content[:200] + "..."
                                if len(passage.content) > 200
                                else passage.content,
                            }
                            for passage in result.get("passages", [])
                        ],
                    }
                    for hop, result in sorted(hop_results.items())
                ],
                "hops_completed": last_hop,
                "timing": {
                    "time_to_first_hop_scoring_seconds": first_hop_scoring_start_seconds,
                    "setup": ctx.setup_timing,
                },
                "phase2": winner.get("trace", {}).get("phase2", {}),
                "phase3": winner.get("trace", {}).get("phase3", {}),
                "generation": {"context_length": winner.get("context_length", 0)},
                "total_time_seconds": round(total_time, 3),
            }

        self._last_query_trace = trace
        await _emit(
            {
                "event": "winner" if winner_event.is_set() else "done",
                "best_hop": best_hop,
                "confidence": round(best_confidence, 4) if best_hop else 0,
                "answer": answer,
                "met_threshold": best_confidence >= confidence_threshold if best_hop else False,
                "total_time_seconds": round(total_time, 3),
                "time_to_first_hop_scoring_seconds": first_hop_scoring_start_seconds,
                "setup_timing": ctx.setup_timing,
                "hop_results": [
                    {
                        "hop": hop,
                        "status": result.get("status", "unknown"),
                        "confidence": round(result.get("confidence", 0), 4),
                    }
                    for hop, result in sorted(hop_results.items())
                ],
            }
        )
        logger.info(
            "Progressive query done in %.2fs - best=hop-%s (confidence=%.3f, met_threshold=%s)",
            total_time,
            best_hop,
            best_confidence,
            best_confidence >= confidence_threshold,
        )
        return answer, trace

    async def query_parallel(
        self,
        question: str,
        threads: Optional[int] = None,
        confidence_threshold: float = 0.85,
        n: Optional[int] = None,
        k: Optional[int] = None,
        M: Optional[int] = None,
        L: Optional[int] = None,
        retrieval_mode: str = "hybrid",
    ) -> Tuple[str, Dict[str, Any]]:
        """Backward-compatible wrapper that delegates to query_progressive."""
        max_hops = threads if threads is not None else self.config.N
        return await self.query_progressive(
            question=question,
            confidence_threshold=confidence_threshold,
            max_hops=max(1, max_hops),
            n=n,
            k=k,
            M=M,
            L=L,
            retrieval_mode=retrieval_mode,
        )

    async def clear_all(self) -> None:
        """Clear all data from Neo4j, pgvector, and Redis."""
        logger.info("Clearing all adt_KAG data from persistent stores...")
        await self.neo4j.clear_graph()
        try:
            await self.triplet_vdb.truncate()
        except Exception as exc:
            logger.warning("Triplet VDB truncate: %s", exc)
        try:
            await self.passage_vdb.truncate()
        except Exception as exc:
            logger.warning("Passage VDB truncate: %s", exc)
        try:
            await self.entity_vdb.truncate()
        except Exception as exc:
            logger.warning("Entity VDB truncate: %s", exc)

        self.redis_store.flush()
        self.kg = None
        self._documents = []
        self._last_query_trace = None
        logger.info("All adt_KAG data cleared")

    def get_stats(self) -> Dict[str, Any]:
        """Return current pipeline statistics."""
        redis_stats = self.redis_store.get_stats()
        if self.kg is None:
            entity_count = 0
            try:
                metadata = self.redis_store.get_all_meta()
                entities_list = metadata.get("entities", [])
                if isinstance(entities_list, list):
                    entity_count = len(entities_list)
                else:
                    entity_count = int(metadata.get("entity_count", 0))
            except Exception:
                pass

            return {
                "status": "not_loaded",
                "documents": len(self._documents),
                "passages": redis_stats.get("passages", 0),
                "entities": entity_count,
                "triplets": redis_stats.get("triplets", 0),
                "redis": redis_stats,
            }

        return {
            "status": "ready",
            "documents": len(self._documents),
            "passages": self.kg.stored_passage_count or len(self.kg.passages),
            "entities": self.kg.stored_entity_count or len(self.kg.entities),
            "triplets": self.kg.stored_triplet_count or len(self.kg.triplets),
            "triple_to_passage_entries": self.kg.stored_phi_count
            or sum(len(values) for values in self.kg.triple_to_passage_index.values()),
            "has_triplet_embeddings": self.kg.triplet_embeddings is not None,
            "has_passage_embeddings": self.kg.passage_embeddings is not None,
            "redis": redis_stats,
            "config": {
                "N": self.config.N,
                "n": self.config.n,
                "k": self.config.k,
                "M": self.config.M,
                "L": self.config.L,
            },
        }

    async def get_stats_async(self) -> Dict[str, Any]:
        """Return stats including Neo4j and pgvector counts."""
        stats = self.get_stats()
        try:
            stats["neo4j"] = await self.neo4j.graph_stats()
        except Exception:
            stats["neo4j"] = {"nodes": 0, "edges": 0}

        try:
            stats["pgvector"] = {
                "triplets": await self.triplet_vdb.count(),
                "passages": await self.passage_vdb.count(),
            }
        except Exception:
            stats["pgvector"] = {"triplets": 0, "passages": 0}

        return stats

    def _extract_reasoning_paths(
        self,
        H_final: List[HyperNode],
        triplet_list: Optional[List[Any]] = None,
    ) -> List[dict]:
        """Extract per-HyperNode reasoning paths as serialized triplet chains."""
        active_triplets = triplet_list if triplet_list is not None else (self.kg.triplets if self.kg else [])
        if not H_final or not active_triplets:
            return []

        paths = []
        for index, hypernode in enumerate(H_final):
            triplets_data = []
            for triplet in hypernode.get_triplets(active_triplets):
                triplets_data.append(
                    {
                        "head": triplet.head,
                        "relation": triplet.relation,
                        "tail": triplet.tail,
                        "head_id": triplet.head_id or "",
                        "tail_id": triplet.tail_id or "",
                    }
                )
            if triplets_data:
                paths.append(
                    {
                        "hypernode_index": index,
                        "distance_to_query": round(hypernode.distance_to_query, 4),
                        "triplets": triplets_data,
                    }
                )
        return paths

    async def get_graph_data(self) -> dict:
        """Return the H_final subgraph for visualization."""
        trace = self._last_query_trace
        if not trace:
            return {"nodes": [], "edges": [], "error": "No query executed yet"}

        phase2 = trace.get("phase2", {})
        hfinal_entity_ids = set(phase2.get("path_entities", []))
        hfinal_edge_ids = {(edge[0], edge[1]) for edge in phase2.get("path_edges", [])}
        return await self.neo4j.get_subgraph_for_visualization(
            hfinal_entity_ids=hfinal_entity_ids,
            hfinal_edge_ids=hfinal_edge_ids,
        )

    async def get_full_graph_data(self) -> dict:
        """Return the entire persisted graph for visualization."""
        return await self.neo4j.get_full_graph_for_visualization()

    async def get_reasoning_paths_graph(self) -> dict:
        """Return reasoning-path graph data from the last query."""
        trace = self._last_query_trace
        if not trace:
            return {"nodes": [], "edges": [], "error": "No query executed yet"}

        numbered_edges = trace.get("numbered_edges") or trace.get("phase2", {}).get("numbered_edges", [])
        if not numbered_edges:
            return {
                "nodes": [],
                "edges": [],
                "error": "No reasoning edges available from the last query.",
            }

        raw_edges_used = trace.get("edges_used") or trace.get("phase2", {}).get("edges_used", [])
        edges_used_nums = set(raw_edges_used) if raw_edges_used else set()

        if edges_used_nums:
            display_edges = [edge for edge in numbered_edges if edge.get("edge_num") in edges_used_nums]
            fallback = False
        else:
            display_edges = numbered_edges
            fallback = True

        if not display_edges:
            return {"nodes": [], "edges": [], "error": "No reasoning edges could be resolved."}

        node_map: Dict[str, dict] = {}
        edge_map: Dict[str, dict] = {}
        for edge in display_edges:
            head_id = edge.get("head_id") or edge.get("head", "").lower().replace(" ", "_")
            tail_id = edge.get("tail_id") or edge.get("tail", "").lower().replace(" ", "_")
            head_label = edge.get("head", "")
            tail_label = edge.get("tail", "")
            edge_num = edge.get("edge_num", 0)
            is_used = edge_num in edges_used_nums

            if head_id and head_id not in node_map:
                node_map[head_id] = {"data": {"id": head_id, "label": head_label, "role": "hfinal"}}
            if tail_id and tail_id not in node_map:
                node_map[tail_id] = {"data": {"id": tail_id, "label": tail_label, "role": "hfinal"}}

            edge_id = f"used-{head_id}-{tail_id}-{edge_num}"
            if head_id and tail_id and edge_id not in edge_map:
                edge_map[edge_id] = {
                    "data": {
                        "id": edge_id,
                        "source": head_id,
                        "target": tail_id,
                        "label": f"[E{edge_num}] {edge.get('relation', '')}" if edge_num else edge.get("relation", ""),
                        "role": "hfinal",
                        "is_used": is_used,
                    }
                }

        result = {
            "nodes": list(node_map.values()),
            "edges": list(edge_map.values()),
            "edges_used": list(edges_used_nums),
        }
        if fallback:
            result["fallback"] = True
            result["info"] = "Showing all H_final reasoning edges (LLM did not cite specific edges)"
        return result

    async def close(self) -> None:
        """Close all persistent store connections."""
        await self.neo4j.close()
        await self.triplet_vdb.close()
        await self.passage_vdb.close()
        await self.entity_vdb.close()
        await close_shared_pg_pool()
        close_redis()
        logger.info("adt_KAG Pipeline connections closed")
