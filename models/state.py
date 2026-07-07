"""
models.state — LangGraph State Definitions for adt_KAG
========================================================
TypedDict state schemas for the ingestion and query pipelines.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class IngestState(TypedDict, total=False):
    """State flowing through the ingestion LangGraph pipeline."""
    documents: List[str]
    chunks: Dict[str, dict]
    doc_ids: List[str]
    extraction_complete: bool
    denoised: bool
    neo4j_stats: Dict[str, int]
    kg_stats: Dict[str, Any]
    errors: Annotated[List[str], operator.add]


class QueryState(TypedDict, total=False):
    """State flowing through the query LangGraph pipeline."""
    query: str
    mode: str
    confidence_threshold: float
    max_hops: int
    n: Optional[int]
    k: Optional[int]
    M: Optional[int]
    L: Optional[int]
    answer: str
    trace: Dict[str, Any]
    errors: Annotated[List[str], operator.add]
