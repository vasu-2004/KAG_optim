"""
ingestion.table_extraction — Deterministic table → fact-passage + triplet parsing
==================================================================================
Many document corpora (spec sheets, forms, incident reports, product catalogs)
carry their most-queried facts inside *tables* — two-column ``Label: Value``
blocks and Markdown pipe-tables — rather than in prose. A fixed-token,
section-blind chunker splits those tables apart, and the LLM OpenIE prompt is
tuned for named-entity relations and explicitly skips trivial "has"/"is a"
attributes — exactly what a table row looks like. As a result table facts often
become neither a clean retrieval unit nor a graph edge.

This module makes table rows **first-class** without an LLM (no cost, no
hallucination). For every detected ``Label: Value`` row it emits:

  1. an atomic **fact Passage** whose content is ``"[<doc_keys>] Label: Value"`` —
     short, self-contained, embeds cleanly, and matches on both the field name
     and the document identifier under BM25; and
  2. an explicit **Triplet** ``(<primary_key>) -[normalized_label]-> (<value>)``
     with a Φ (triple→passage) weight, so graph traversal can answer the lookup
     directly.

It is driven purely by *structure* (a label line followed by a value, or pipe
tables), not by any domain-specific field names, so it generalizes across
corpora. A small set of well-known label names is used *only* to pick out the
document-level primary key / metadata for propagation; everything else is
generic.
"""
from __future__ import annotations

import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple

from models.schemas import Passage, Triplet

logger = logging.getLogger("adt_KAG")


# ── Tunables ──────────────────────────────────────────────────────────────────
_MAX_LABEL_LEN = 60          # a field label is short; longer ⇒ probably prose
_MAX_LABEL_WORDS = 8
_MAX_VALUE_LEN = 300         # a cell value is bounded; longer ⇒ probably prose
_FACT_CHUNK_INDEX_BASE = 1_000_000   # keep fact passages from colliding with narrative chunk indices

# Generic identifier patterns used to derive a document's primary key when the
# corpus does not label one explicitly. These are broad, not corpus-specific:
# they simply recognise "code-like" tokens that queries tend to key on.
_ID_PATTERNS = [
    re.compile(r"\b[A-Z]{2,4}\d{2}[A-Z]{2}\d{3}\b"),   # NTSB accident no. e.g. CEN21LA070, DCA09FA065
    re.compile(r"\bN\d{1,5}[A-Z]{0,2}\b"),             # US aircraft registration e.g. N247DY, N961LL
    re.compile(r"\b[A-Z]-[A-Z]{3,4}\b"),               # ICAO-style registration e.g. C-FEFQ
]

# Label names (lowercased) that, when found, are treated as document-level keys
# to propagate onto every passage. Purely additive — absence is fine.
_PRIMARY_KEY_LABELS = ("accident number", "incident number", "report number", "case number", "docket")
_DOC_KEY_LABELS = _PRIMARY_KEY_LABELS + (
    "registration", "aircraft", "make/model", "model", "location", "date & time", "date",
)

# A line that is *only* a label: starts capitalized, ends with a single colon,
# no interior sentence punctuation. Matches both real markdown and the flattened
# "Label:\nValue" form that PDF extractors emit for 2-column layouts.
_LABEL_LINE = re.compile(r"^([A-Z][A-Za-z0-9 /()'’&,.\-]{0,%d}):$" % _MAX_LABEL_LEN)
# Inline "Label: Value" on one line.
_INLINE_KV = re.compile(r"^([A-Z][A-Za-z0-9 /()'’&,.\-]{0,%d}):\s+(\S.*)$" % _MAX_LABEL_LEN)


def _norm_relation(label: str) -> str:
    """Normalize a field label into a lowercase relation phrase.

    "Aircraft Damage" → "aircraft damage"; "Date & Time" → "date time".
    """
    label = label.strip().rstrip(":").strip()
    label = re.sub(r"[^A-Za-z0-9 ]+", " ", label)
    return re.sub(r"\s+", " ", label).strip().lower()


def _looks_like_label(text: str) -> bool:
    t = text.strip()
    if not t or len(t) > _MAX_LABEL_LEN:
        return False
    if len(t.split()) > _MAX_LABEL_WORDS:
        return False
    return True


# Generic page-footer / running-header noise, e.g. "Page 7 of 8".
_FOOTER_NOISE = re.compile(r"^\s*Page\s+\d+\s+of\s+\d+\s*$", re.IGNORECASE)


def _looks_like_value(text: str) -> bool:
    t = text.strip()
    if not t or len(t) > _MAX_VALUE_LEN:
        return False
    # A value line that is itself a bare label is a table header, not a value.
    if _LABEL_LINE.match(t):
        return False
    # Drop page-footer / pagination noise that bleeds into flattened PDF text.
    if _FOOTER_NOISE.match(t):
        return False
    return True


def extract_doc_keys(markdown: str, doc_id: str) -> Tuple[List[str], Optional[str], Dict[str, str]]:
    """Derive document-level keys for propagation.

    Returns ``(doc_keys, primary_key, key_values)`` where *doc_keys* is a
    de-duplicated list of identifier strings, *primary_key* is the single best
    identifier to use as the head of table triplets (falls back to *doc_id*),
    and *key_values* maps well-known label → value for building a header line.
    """
    key_values: Dict[str, str] = {}
    kv_pairs = _iter_label_value_pairs(markdown)
    for label, value in kv_pairs:
        lname = _norm_relation(label)
        if lname in {_norm_relation(l) for l in _DOC_KEY_LABELS} and lname not in key_values:
            key_values[lname] = value.strip()

    doc_keys: List[str] = []

    # Primary key: an explicitly-labelled primary id, else a pattern match.
    primary_key: Optional[str] = None
    for plabel in _PRIMARY_KEY_LABELS:
        pn = _norm_relation(plabel)
        if pn in key_values and key_values[pn]:
            primary_key = key_values[pn].split()[0].strip().strip(".")
            break
    if primary_key is None:
        for pat in _ID_PATTERNS:
            m = pat.search(markdown)
            if m:
                primary_key = m.group(0)
                break

    # Collect propagatable identifiers: primary key + registration + any
    # pattern-matched ids appearing near the top of the document.
    if primary_key:
        doc_keys.append(primary_key)
    for pat in _ID_PATTERNS:
        for m in pat.finditer(markdown[:4000]):
            tok = m.group(0)
            if tok not in doc_keys:
                doc_keys.append(tok)

    if not primary_key:
        primary_key = doc_id

    return doc_keys, primary_key, key_values


def build_doc_header(primary_key: str, key_values: Dict[str, str]) -> str:
    """Build a compact one-line header to prepend to narrative chunks so every
    chunk carries the document's stable keys (e.g. for keyword retrieval)."""
    parts: List[str] = []
    if primary_key:
        parts.append(primary_key)
    for label in ("registration", "aircraft", "make model", "model", "location", "date time", "date"):
        if label in key_values and key_values[label]:
            parts.append(f"{label}: {key_values[label]}")
    if not parts:
        return ""
    return "[" + " | ".join(parts) + "]"


def _iter_label_value_pairs(markdown: str) -> List[Tuple[str, str]]:
    """Yield ``(label, value)`` pairs from 2-column ``Label:``/value blocks.

    Handles both the inline ``Label: Value`` form and the flattened
    ``Label:\\nValue`` form produced by PDF extractors for 2-column layouts.
    """
    pairs: List[Tuple[str, str]] = []
    lines = [ln.rstrip() for ln in markdown.splitlines()]
    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue

        inline = _INLINE_KV.match(raw)
        if inline:
            label, value = inline.group(1), inline.group(2)
            if _looks_like_label(label) and _looks_like_value(value):
                pairs.append((label, value))
            i += 1
            continue

        label_only = _LABEL_LINE.match(raw)
        if label_only:
            # Look ahead to the next non-empty line for the value.
            j = i + 1
            while j < n and not lines[j].strip():
                j += 1
            if j < n:
                value = lines[j].strip()
                if _looks_like_value(value) and not _LABEL_LINE.match(value) and not _INLINE_KV.match(value):
                    pairs.append((label_only.group(1), value))
                    i = j + 1
                    continue
        i += 1
    return pairs


def _iter_pipe_table_rows(markdown: str) -> List[Tuple[str, str]]:
    """Yield ``(label, value)`` pairs from GitHub-style Markdown pipe tables.

    For a 2-column table, col0=label, col1=value. For wider tables, the first
    row is treated as the header and each body cell becomes
    ``(header, cell)`` — generic and layout-agnostic.
    """
    pairs: List[Tuple[str, str]] = []
    lines = markdown.splitlines()
    block: List[str] = []

    def _flush(rows: List[str]):
        cells = [
            [c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))]
            for r in rows
        ]
        # Drop separator rows like |---|---|
        cells = [c for c in cells if not all(re.fullmatch(r":?-{2,}:?", x or "") for x in c)]
        if len(cells) < 2:
            return
        width = max(len(c) for c in cells)
        if width == 2:
            for row in cells:
                if len(row) >= 2 and _looks_like_label(row[0]) and _looks_like_value(row[1]):
                    pairs.append((row[0], row[1]))
        elif width >= 3:
            header = cells[0]
            for row in cells[1:]:
                for ci in range(1, min(len(row), len(header))):
                    label, value = header[ci], row[ci]
                    if _looks_like_label(label) and _looks_like_value(value):
                        # Prefix with the row's first cell (its entity) for context.
                        row_key = row[0].strip()
                        full_label = f"{row_key} {label}".strip() if row_key else label
                        pairs.append((full_label, value))

    for ln in lines:
        if ln.strip().startswith("|") or ("|" in ln and ln.count("|") >= 2):
            block.append(ln)
        else:
            if block:
                _flush(block)
                block = []
    if block:
        _flush(block)
    return pairs


def extract_table_facts(
    markdown: str,
    doc_id: str,
    doc_keys: List[str],
    primary_key: str,
) -> List[Passage]:
    """Parse *markdown* and return atomic fact passages (each carrying one
    deterministic triplet) for every table row we can confidently structure.

    Deduplicates identical (label, value) pairs. Never raises — on any parse
    problem it returns whatever it has collected so far.
    """
    try:
        pairs = _iter_label_value_pairs(markdown) + _iter_pipe_table_rows(markdown)
    except Exception as exc:  # pragma: no cover — defensive; ingestion must not break
        logger.warning("table_extraction: parse failed for %s: %s", doc_id, exc)
        return []

    key_prefix = " | ".join(doc_keys) if doc_keys else (primary_key or doc_id)
    seen: set = set()
    fact_passages: List[Passage] = []

    for idx, (label, value) in enumerate(pairs):
        label_c = label.strip().rstrip(":").strip()
        value_c = value.strip()
        if not label_c or not value_c:
            continue
        dedup_key = (label_c.lower(), value_c.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        content = f"[{key_prefix}] {label_c}: {value_c}"
        relation = _norm_relation(label_c)
        triplet = Triplet(
            head=primary_key,
            relation=relation or "has attribute",
            tail=value_c,
            description=content,
            keywords=label_c,
        )
        passage_id = hashlib.md5(
            f"{doc_id}::fact::{label_c.lower()}::{value_c.lower()}".encode()
        ).hexdigest()[:16]
        fact_passages.append(Passage(
            passage_id=passage_id,
            content=content,
            doc_id=doc_id,
            chunk_index=_FACT_CHUNK_INDEX_BASE + idx,
            triplets=[triplet],
            section="table",
            doc_keys=list(doc_keys),
            is_fact=True,
        ))

    if fact_passages:
        logger.info(
            "table_extraction[%s]: %d fact rows (primary_key=%s, doc_keys=%s)",
            doc_id, len(fact_passages), primary_key, doc_keys,
        )
    return fact_passages


def process_document(doc_id: str, content: str) -> Tuple[str, List[Passage], List[str]]:
    """One-shot helper: given a document's markdown, return
    ``(header, fact_passages, doc_keys)``.

    ``header`` is a compact key line to prepend to narrative chunks; callers
    that don't want it can ignore it.
    """
    doc_keys, primary_key, key_values = extract_doc_keys(content, doc_id)
    header = build_doc_header(primary_key, key_values)
    fact_passages = extract_table_facts(content, doc_id, doc_keys, primary_key)
    return header, fact_passages, doc_keys
