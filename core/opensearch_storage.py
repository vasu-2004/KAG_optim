"""
core/opensearch_storage.py — Lexical (BM25) passage index for adt_KAG
====================================================================
A thin, **optional** wrapper around an OpenSearch/Elasticsearch index that
provides the sparse/keyword arm of hybrid retrieval. Dense embeddings represent
rare alphanumeric identifiers (accident numbers, registrations, part numbers)
poorly, so ID- and keyword-heavy queries need exact-term matching that BM25
provides. Results are fused with the dense + graph arms via Reciprocal Rank
Fusion in ``retrieval.evidence_localization``.

Design goal: **never break ingestion or query**. If ``opensearch-py`` is not
installed, the feature is disabled, or the server is unreachable, every method
degrades to a safe no-op (indexing silently skips, search returns ``[]``) and
the system falls back to its existing dense + graph retrieval.

Index mapping keeps identifiers intact: ``content`` uses the standard analyzer
for normal recall, while ``content_raw`` uses a ``whitespace`` + ``lowercase``
analyzer so tokens like ``ERA12IA114`` / ``N247DY`` stay single, exactly
matchable terms (the standard analyzer would split them).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from core.config import get_kag_settings

logger = logging.getLogger("adt_KAG")


_INDEX_SETTINGS = {
    "settings": {
        "analysis": {
            "analyzer": {
                "id_preserving": {
                    "type": "custom",
                    "tokenizer": "whitespace",
                    "filter": ["lowercase"],
                }
            }
        }
    },
    "mappings": {
        "properties": {
            "content": {
                "type": "text",
                "analyzer": "standard",
                "fields": {"raw": {"type": "text", "analyzer": "id_preserving"}},
            },
            "doc_id": {"type": "keyword"},
            "section": {"type": "keyword"},
            "doc_keys": {"type": "keyword"},
            "chunk_index": {"type": "integer"},
        }
    },
}


class AdtKagOpenSearchStorage:
    """Optional BM25 index over passages. All operations degrade to no-ops when
    OpenSearch is unavailable so the rest of the pipeline is unaffected."""

    def __init__(self) -> None:
        cfg = get_kag_settings()
        self.enabled = bool(cfg.opensearch_enabled)
        self.index = cfg.opensearch_index
        self._client = None
        self._init_attempted = False
        self._url = cfg.opensearch_url
        self._user = cfg.opensearch_user
        self._password = cfg.opensearch_password
        self._verify = cfg.opensearch_verify_certs
        if not self.enabled:
            logger.info("OpenSearch lexical arm disabled (opensearch_enabled=false)")

    # ── connection ────────────────────────────────────────────────────────────
    def _get_client(self):
        if not self.enabled:
            return None
        if self._client is not None:
            return self._client
        if self._init_attempted:
            return None
        self._init_attempted = True
        try:
            from opensearchpy import OpenSearch  # type: ignore

            auth = (self._user, self._password) if self._user else None
            client = OpenSearch(
                hosts=[self._url],
                http_auth=auth,
                use_ssl=self._url.startswith("https"),
                verify_certs=self._verify,
                ssl_show_warn=False,
                timeout=10,
            )
            if not client.ping():
                raise ConnectionError(f"ping failed for {self._url}")
            self._client = client
            self._ensure_index()
            logger.info("OpenSearch connected → %s (index=%s)", self._url, self.index)
            return self._client
        except Exception as exc:
            logger.warning(
                "OpenSearch unavailable (%s) — lexical arm disabled, "
                "falling back to dense+graph retrieval", exc,
            )
            self.enabled = False
            return None

    def _ensure_index(self) -> None:
        try:
            if not self._client.indices.exists(index=self.index):
                self._client.indices.create(index=self.index, body=_INDEX_SETTINGS)
                logger.info("OpenSearch created index %s", self.index)
        except Exception as exc:
            logger.warning("OpenSearch index ensure failed: %s", exc)

    @property
    def available(self) -> bool:
        return self._get_client() is not None

    # ── writes ────────────────────────────────────────────────────────────────
    def index_passages(self, passages: List[Dict[str, Any]]) -> int:
        """Bulk-index passage dicts ``{passage_id, content, doc_id, section,
        doc_keys, chunk_index}``. Returns the number indexed (0 if unavailable)."""
        client = self._get_client()
        if client is None or not passages:
            return 0
        try:
            from opensearchpy.helpers import bulk  # type: ignore

            actions = [
                {
                    "_index": self.index,
                    "_id": p["passage_id"],
                    "_source": {
                        "content": p.get("content", ""),
                        "doc_id": p.get("doc_id", ""),
                        "section": p.get("section", "narrative"),
                        "doc_keys": p.get("doc_keys", []),
                        "chunk_index": p.get("chunk_index", 0),
                    },
                }
                for p in passages
            ]
            success, _ = bulk(client, actions, refresh=True)
            logger.info("OpenSearch indexed %d passages", success)
            return int(success)
        except Exception as exc:
            logger.warning("OpenSearch index_passages failed (continuing): %s", exc)
            return 0

    def clear(self) -> None:
        """Delete + recreate the index (baseline full-rebuild semantics)."""
        client = self._get_client()
        if client is None:
            return
        try:
            if client.indices.exists(index=self.index):
                client.indices.delete(index=self.index)
            self._ensure_index()
            logger.info("OpenSearch index %s cleared", self.index)
        except Exception as exc:
            logger.warning("OpenSearch clear failed (continuing): %s", exc)

    # ── reads ─────────────────────────────────────────────────────────────────
    def search(
        self,
        query: str,
        top_k: int = 30,
        doc_id: Optional[str] = None,
        boost_terms: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Return ``[(passage_id, bm25_score)]`` ordered by relevance.

        ``doc_id`` scopes the search to one document; ``boost_terms`` (e.g.
        identifiers detected in the query) are matched against the
        identifier-preserving subfield to rank exact-ID hits first.
        """
        client = self._get_client()
        if client is None or not query.strip():
            return []
        should = [
            {"match": {"content": {"query": query}}},
            {"match": {"content.raw": {"query": query, "boost": 2.0}}},
        ]
        for term in (boost_terms or []):
            should.append({"term": {"doc_keys": {"value": term, "boost": 5.0}}})
            should.append({"match": {"content.raw": {"query": term, "boost": 4.0}}})
        bool_query: Dict[str, Any] = {"should": should, "minimum_should_match": 1}
        if doc_id:
            bool_query["filter"] = [{"term": {"doc_id": doc_id}}]
        try:
            resp = client.search(
                index=self.index,
                body={"size": top_k, "query": {"bool": bool_query}},
            )
            return [
                (hit["_id"], float(hit["_score"]))
                for hit in resp.get("hits", {}).get("hits", [])
            ]
        except Exception as exc:
            logger.warning("OpenSearch search failed (returning empty): %s", exc)
            return []

    def count(self) -> int:
        client = self._get_client()
        if client is None:
            return 0
        try:
            return int(client.count(index=self.index).get("count", 0))
        except Exception:
            return 0
