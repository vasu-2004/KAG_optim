"""ingestion — Knowledge Graph Construction & Denoising for adt_KAG."""
from .pipeline import run_ingestion_pipeline
from .kg_construction import (
    KnowledgeGraph,
    push_kg_to_persistent_stores,
    load_kg_from_persistent_stores,
    chunk_document,
    extract_triplets_from_passage,
    _batch_embed,
)
from .incremental import run_incremental_ingestion
