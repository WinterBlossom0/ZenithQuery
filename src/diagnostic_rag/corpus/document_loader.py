"""
Medical document loader and chunking engine.

Loads the PubMed/PMC corpus from JSONL format and chunks documents into
retrieval-sized segments optimized for BioClinical ModernBERT's 8192-token
context window.

Chunking strategy:
    - Full-text papers: 512-word chunks with 80-word overlap (longer chunks
      for the 8192-token encoder vs the old 260-word for 512-token models)
    - Abstract-only papers: typically 1-2 chunks
    - Superseded papers are excluded (contradiction detection)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from ..core.settings import settings


@dataclass(frozen=True)
class MedicalDocument:
    """A single medical document from the corpus.

    Attributes:
        doc_id: Unique document identifier (e.g., "PMID12345").
        title: Document title.
        abstract: Paper abstract text.
        full_text: Full body text from PMC (empty if abstract-only).
        source: Source collection ("pubmed" or "pmc-fulltext").
        pmid: PubMed identifier (None if not from PubMed).
        pmc_id: PubMed Central identifier (None if no full text).
    """
    doc_id: str
    title: str
    abstract: str
    full_text: str
    source: str
    pmid: str | None = None
    pmc_id: str | None = None


@dataclass(frozen=True)
class Chunk:
    """A retrieval-sized document chunk.

    Attributes:
        chunk_id: Unique chunk identifier (doc_id-order).
        doc_id: Parent document identifier.
        title: Document title (inherited from parent).
        text: Chunk text content.
        source: Source collection.
        pmid: PubMed identifier (inherited from parent).
        order: Chunk order within the document (0-indexed).
        is_full_text: Whether this chunk comes from full-text content.
    """
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str
    pmid: str | None
    order: int
    is_full_text: bool


def load_corpus(path: Path | None = None) -> list[MedicalDocument]:
    """
    Load all non-superseded papers from the corpus JSONL file.

    Each line in the JSONL file is a JSON object representing a paper.
    Papers marked as "superseded" (by contradiction detection) are excluded.

    Args:
        path: Path to the corpus JSONL file. Defaults to settings.data_path.

    Returns:
        List of MedicalDocument objects.

    Raises:
        FileNotFoundError: If the corpus file does not exist.
        ValueError: If the corpus file is empty after filtering.
    """
    corpus_path = path or settings.data_path

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"Corpus file not found at {corpus_path}. "
            f"Run: python -m src.diagnostic_rag.corpus.download_corpus --large"
        )

    documents: list[MedicalDocument] = []
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                # Strict mode: a malformed corpus line is a data-integrity
                # failure that must surface loudly — the corpus is the source
                # of truth for clinical retrieval and silent skips would
                # hide poisoning or truncation.
                raise ValueError(
                    f"Corpus file {corpus_path} contains malformed JSON on "
                    f"line {line_number}: {exc}"
                ) from exc

            # Skip superseded papers (contradiction detection)
            if row.get("superseded"):
                continue

            documents.append(
                MedicalDocument(
                    doc_id=str(row.get("doc_id") or f"PMID{row.get('pmid', '')}"),
                    title=row.get("title", ""),
                    abstract=row.get("abstract", ""),
                    full_text=row.get("full_text", ""),
                    source=row.get("source", "pubmed"),
                    pmid=str(row["pmid"]) if row.get("pmid") else None,
                    pmc_id=str(row.get("pmc_id", "")) or None,
                )
            )

    if not documents:
        raise ValueError(
            f"Corpus file {corpus_path} is empty after filtering. "
            f"Run: python -m src.diagnostic_rag.corpus.download_corpus --large"
        )

    return documents


def chunk_documents(
    documents: Iterable[MedicalDocument],
    max_words: int = 512,
    overlap_words: int = 80,
) -> list[Chunk]:
    """
    Chunk documents into retrieval-sized segments.

    Optimized for BioClinical ModernBERT's 8192-token context:
    - 512-word chunks (vs 260-word for old 512-token models)
    - 80-word overlap for context continuity
    - Full-text papers get many chunks; abstracts get 1-2

    Args:
        documents: Iterable of MedicalDocument objects.
        max_words: Maximum words per chunk.
        overlap_words: Word overlap between consecutive chunks.

    Returns:
        List of Chunk objects.
    """
    chunks: list[Chunk] = []

    for doc in documents:
        # Prefer full-text over abstract when available
        if doc.full_text and len(doc.full_text) > 200:
            content = doc.full_text
            is_ft = True
        else:
            content = doc.abstract
            is_ft = False

        if not content:
            continue

        words = content.split()
        if not words:
            continue

        # Calculate chunk start positions
        starts = (
            [0] if len(words) <= max_words
            else list(range(0, len(words), max_words - overlap_words))
        )

        for order, start in enumerate(starts):
            window = words[start:start + max_words]
            if not window:
                continue
            chunk_text = " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{order}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=chunk_text,
                    source=doc.source,
                    pmid=doc.pmid,
                    order=order,
                    is_full_text=is_ft,
                )
            )
            if start + max_words >= len(words):
                break

    return chunks
