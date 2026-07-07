"""
models.schemas — Pydantic Data Models for adt_KAG Pipeline
============================================================
Validated, self-documenting models used across the adt_KAG pipeline.
"""
from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Set

import numpy as np
from pydantic import BaseModel, Field
from core.config import get_kag_settings


# ═══════════════════════════════════════════════════════════════════════════════
#  Core Data Structures (dataclasses for performance-critical paths)
# ═══════════════════════════════════════════════════════════════════════════════


def make_entity_id(name: str, description: str = "", entity_type: str = "") -> str:
    """Generate a stable entity ID: ``ent-{hash}``.

    The hash includes the canonical (lowercased, stripped) entity name.
    When *entity_type* is provided it is appended to the hash input so
    that homonyms with different types (e.g. "apple" the company vs
    "apple" the fruit) receive distinct IDs.

    The ``description`` parameter is accepted for backward compatibility
    but is **not** included in the hash.
    """
    canonical = name.lower().strip()
    etype = (entity_type or "").strip().lower()
    if etype:
        canonical = f"{canonical}::{etype}"
    return "ent-" + hashlib.md5(canonical.encode()).hexdigest()[:12]


@dataclass
class Triplet:
    """A single relational triplet (head, relation, tail) with descriptions."""
    head: str
    relation: str
    tail: str
    description: str = ""
    keywords: str = ""
    head_id: str = ""
    tail_id: str = ""

    @property
    def key(self) -> str:
        return f"{self.head.lower().strip()}||{self.relation.lower().strip()}||{self.tail.lower().strip()}"

    @property
    def relation_id(self) -> str:
        """Generate a stable relation ID: rel-{hash of key+description}.

        Always includes head|relation|tail so that relations between
        different entity pairs but identical descriptions get distinct IDs.
        """
        base = f"{self.head.lower().strip()}|{self.relation.lower().strip()}|{self.tail.lower().strip()}"
        text = f"{base}|{self.description}" if self.description else base
        return "rel-" + hashlib.md5(text.encode()).hexdigest()[:12]

    def serialize(self) -> str:
        return f"{self.head} {self.relation} {self.tail}"

    def serialize_rich(self) -> str:
        """Serialize with description for richer embeddings."""
        parts = [f"{self.head} {self.relation} {self.tail}"]
        if self.description:
            parts.append(self.description)
        if self.keywords:
            parts.append(self.keywords)
        return " — ".join(parts)

    def to_dict(self) -> dict:
        return {"head": self.head, "relation": self.relation, "tail": self.tail,
                "description": self.description, "keywords": self.keywords,
                "head_id": self.head_id, "tail_id": self.tail_id}

    @classmethod
    def from_dict(cls, d: dict) -> "Triplet":
        return cls(head=d["head"], relation=d["relation"], tail=d["tail"],
                   description=d.get("description", ""), keywords=d.get("keywords", ""),
                   head_id=d.get("head_id", ""), tail_id=d.get("tail_id", ""))

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, Triplet) and self.key == other.key

    def __repr__(self):
        return f"Triplet({self.head!r}, {self.relation!r}, {self.tail!r})"


@dataclass
class Passage:
    """A text passage with its metadata.

    ``section``   — coarse origin of the passage ("narrative" for LLM-extracted
                     prose chunks, "table" for deterministic table-row facts).
    ``doc_keys``  — stable document identifiers (accident number, registration,
                     etc.) propagated onto every passage so keyword/dense
                     retrieval can tie any chunk back to its document.
    ``is_fact``   — True for atomic table-row fact passages that already carry
                     deterministic triplets and must skip LLM OpenIE.
    """
    passage_id: str
    content: str
    doc_id: str
    chunk_index: int
    triplets: List[Triplet] = field(default_factory=list)
    section: str = "narrative"
    doc_keys: List[str] = field(default_factory=list)
    is_fact: bool = False

    def to_dict(self) -> dict:
        return {"passage_id": self.passage_id, "content": self.content,
                "doc_id": self.doc_id, "chunk_index": self.chunk_index,
                "triplets": [t.to_dict() for t in self.triplets],
                "section": self.section, "doc_keys": self.doc_keys,
                "is_fact": self.is_fact}

    @classmethod
    def from_dict(cls, d: dict) -> "Passage":
        return cls(passage_id=d["passage_id"], content=d["content"],
                   doc_id=d["doc_id"], chunk_index=d["chunk_index"],
                   triplets=[Triplet.from_dict(t) for t in d.get("triplets", [])],
                   section=d.get("section", "narrative"),
                   doc_keys=d.get("doc_keys", []),
                   is_fact=d.get("is_fact", False))


@dataclass
class TripleToPassageEntry:
    """An entry in the Triple-to-Passage Index Φ."""
    passage_id: str
    weight: float

    def to_dict(self) -> dict:
        return {"passage_id": self.passage_id, "weight": self.weight}

    @classmethod
    def from_dict(cls, d: dict) -> "TripleToPassageEntry":
        return cls(passage_id=d["passage_id"], weight=d["weight"])


@dataclass
class KnowledgeGraph:
    """The knowledge graph G = (V, E) with Triple-to-Passage Index Φ."""
    entities: Set[str] = field(default_factory=set)
    entity_descriptions: Dict[str, str] = field(default_factory=dict)
    entity_types: Dict[str, str] = field(default_factory=dict)
    triplets: List[Triplet] = field(default_factory=list)
    triplet_embeddings: Optional[np.ndarray] = None
    triple_to_passage_index: Dict[str, List[TripleToPassageEntry]] = field(
        default_factory=lambda: defaultdict(list)
    )
    passages: Dict[str, Passage] = field(default_factory=dict)
    passage_contents: List[str] = field(default_factory=list)
    passage_ids: List[str] = field(default_factory=list)
    passage_embeddings: Optional[np.ndarray] = None
    adjacency: Dict[str, Set[int]] = field(default_factory=lambda: defaultdict(set))
    relation_id_to_index: Dict[str, int] = field(default_factory=dict)
    entity_name_to_id: Dict[str, str] = field(default_factory=dict)
    stored_entity_count: int = 0
    stored_triplet_count: int = 0
    stored_passage_count: int = 0
    stored_phi_count: int = 0


# ═══════════════════════════════════════════════════════════════════════════════
#  Configuration (Pydantic validated)
# ═══════════════════════════════════════════════════════════════════════════════

class AdtKagConfig(BaseModel):
    """adt_KAG framework hyperparameters (from Table 3 in the paper)."""
    N: int = Field(default=2, ge=1, le=10, description="Number of expansion hops")
    n: int = Field(default=3, ge=1, le=20, description="Initial seed triple size")
    k: int = Field(default=50, ge=1, le=500, description="HyperNode beam search size")
    M: int = Field(default=4, ge=1, le=20, description="Quota for logical path-guided passages")
    L: int = Field(default=5, ge=1, le=50, description="Number of naive chunks added by dense retrieval")
    chunk_max_tokens: int = Field(default=1200, ge=100, le=8000)
    chunk_overlap_tokens: int = Field(default=100, ge=0, le=1000)
    embedding_batch_size: int = Field(default=256, ge=1, le=512)

    model_config = {"frozen": False, "extra": "ignore"}

    @classmethod
    def from_env(cls) -> AdtKagConfig:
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


# ═══════════════════════════════════════════════════════════════════════════════
#  API Response Models (Pydantic)
# ═══════════════════════════════════════════════════════════════════════════════

class QueryParamSchema(BaseModel):
    """Controls how a retrieval query is executed."""
    mode: Literal["hybrid", "graph_only"] = Field(default="hybrid")
    confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    max_hops: int = Field(default=10, ge=1, le=10)
    N: Optional[int] = None
    n: Optional[int] = None
    k: Optional[int] = None
    M: Optional[int] = None
    L: Optional[int] = None

    model_config = {"frozen": False, "extra": "ignore"}


class GraphStats(BaseModel):
    """Node / edge counts from the knowledge graph."""
    nodes: int = 0
    edges: int = 0


class IngestResult(BaseModel):
    """Structured response from ingestion endpoints."""
    status: str = "ok"
    message: str = ""
    doc_id: str = ""
    num_passages: int = 0
    num_entities: int = 0
    num_triplets: int = 0
    elapsed_seconds: float = 0.0
    neo4j: Optional[Dict[str, Any]] = None


class QueryResult(BaseModel):
    """Structured response from query endpoints."""
    status: str = "ok"
    query: str = ""
    answer: str = ""
    trace: Optional[Dict[str, Any]] = None
