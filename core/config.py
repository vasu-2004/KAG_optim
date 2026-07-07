"""
core/config.py - Centralized Pydantic settings for adt_KAG.

All environment-variable access should go through this module.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from dotenv import load_dotenv

load_dotenv(override=True)

class KAGSettings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore",
    )

    # Server
    port: int = Field(default=8034)

    # LLM/provider configuration
    model_provider: str = Field(default="google_genai")
    default_llm_provider: str = Field(default="google_genai")
    model_name: str = Field(default="gemini-2.5-flash")
    entity_extraction_model: str = Field(default="gemini-2.5-flash-lite")
    entity_extraction_max_gleaning: int = Field(default=3)

    # Auth / provider credentials
    google_api_key: str = Field(default="")
    openai_api_key: str = Field(default="")
    anthropic_api_key: str = Field(default="")
    model_project_id: str = Field(default="")
    model_location: str = Field(default="us-central1")
    model_service_account_json: str = Field(default="")

    # Embedding/LLM runtime tuning
    google_embedding_model: str = Field(default="")
    llm_max_concurrency: int = Field(default=6)
    embedding_max_concurrency: int = Field(default=5)
    query_embedding_cache_size: int = Field(default=128)
    embedding_request_retries: int = Field(default=3)
    llm_max_retries: int = Field(default=4)
    adt_kag_max_output_tokens: Optional[int] = Field(default=None)
    llm_max_output_tokens: int = Field(default=2048)

    # Reporting
    ingestion_metrics_file: str = Field(default="ingestion_metrics.log")
    adt_kag_price_overrides: str = Field(default="")

    # Neo4j
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_username: str = Field(default="neo4j")
    neo4j_password: str = Field(default="neo4j_password")
    neo4j_database: str = Field(default="neo4j")
    neo4j_force_direct_bolt: bool = Field(default=False)

    # PostgreSQL / pgvector
    pg_uri: str = Field(default="")
    pg_host: str = Field(default="localhost")
    pg_port: int = Field(default=5432)
    pg_user: str = Field(default="postgres")
    pg_password: str = Field(default="postgres")
    pg_database: str = Field(default="kag2")

    # Legacy postgres fallbacks (still supported)
    adt_pg_db_user: str = Field(default="")
    adt_pg_db_password: str = Field(default="")
    adt_pg_db_host: str = Field(default="")
    adt_pg_db_port: str = Field(default="")

    # Redis
    redis_host: str = Field(default="localhost")
    redis_port: int = Field(default=6379)
    redis_db: int = Field(default=0)
    redis_password: str = Field(default="")

    # OpenSearch (lexical / BM25 arm — optional, degrades gracefully when off)
    opensearch_enabled: bool = Field(default=True)
    opensearch_url: str = Field(default="http://localhost:9200")
    opensearch_index: str = Field(default="adt_kag_passages")
    opensearch_user: str = Field(default="")
    opensearch_password: str = Field(default="")
    opensearch_verify_certs: bool = Field(default=False)

    # Hybrid fusion (sparse + dense + logical)
    lexical_candidate_pool: int = Field(default=30)   # BM25 hits fetched before fusion
    dense_candidate_pool: int = Field(default=30)     # dense hits fetched before fusion
    rrf_k: int = Field(default=60)                     # Reciprocal Rank Fusion constant
    enable_table_extraction: bool = Field(default=True)
    prepend_doc_header: bool = Field(default=True)

    # Answer style: "extractive" (terse, faithful) or "rich" (verbose markdown)
    adt_kag_answer_style: str = Field(default="extractive")

    # Hyperparameters and retrieval tuning
    adt_kag_expansion_hops: int = Field(default=2)
    adt_kag_initial_triple_size: int = Field(default=3)
    adt_kag_beam_size: int = Field(default=50)
    adt_kag_logical_quota: int = Field(default=4)
    adt_kag_context_size: int = Field(default=5)
    adt_kag_naive_chunks: Optional[int] = Field(default=None)
    chunk_max_tokens: int = Field(default=1200)
    chunk_overlap_tokens: int = Field(default=100)
    embedding_batch_size: int = Field(default=256)
    max_concurrent_hop_scoring: int = Field(default=3)

    # Ingestion performance tuning
    extraction_batch_size: int = Field(default=0)   # 0 = stream all chunks through the LLM semaphore
    adaptive_gleaning: bool = Field(default=True)    # skip gleaning rounds when first pass is already dense
    adaptive_gleaning_min_entities: int = Field(default=8)
    # Edge-merge: "smart" = LLM only when relations genuinely conflict,
    # "heuristic" = never call the LLM (deterministic pick), "llm" = always LLM (legacy)
    adt_kag_edge_merge_mode: str = Field(default="smart")
    kmeans_n_init: int = Field(default=3)
    kmeans_max_iter: int = Field(default=100)

    @property
    def effective_naive_chunks(self) -> int:
        return (
            self.adt_kag_naive_chunks
            if self.adt_kag_naive_chunks is not None
            else self.adt_kag_context_size
        )


@lru_cache(maxsize=1)
def get_kag_settings() -> KAGSettings:
    return KAGSettings()
