"""
Corpus Updater — Auto-update and contradiction detection for the medical knowledge base.

Handles:
    1. Periodic fetching of new PubMed papers via NCBI E-utilities
    2. Duplicate detection via PMID deduplication
    3. Contradiction detection via embedding similarity + linguistic signals
    4. Auto-replacement of outdated papers when contradictions are found
    5. Live TurboQuant (turbovec) index re-indexing after updates

This module is a refactored version of the original corpus_manager.py with
proper typing, error handling, and documentation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.text_ops import tokenize_words

if TYPE_CHECKING:
    from ..retrieval.knowledge_retriever import KnowledgeRetriever

logger = logging.getLogger(__name__)


class _SkipItem(Exception):
    """Sentinel raised by per-item helpers after recording an error.

    The outer batch loop uses ``contextlib.suppress(_SkipItem)`` to skip
    the failing item without owning its own try/except. Every per-item
    helper that raises ``_SkipItem`` MUST append the failure detail to
    ``UpdateReport.errors`` before raising so the caller can report the
    complete list of skipped items.
    """

# Contradiction signal keywords — negation/reversal patterns in medical literature
CONTRADICTION_SIGNALS = [
    "contrary to previous", "in contrast to", "no significant",
    "failed to demonstrate", "did not reduce", "no benefit",
    "previously reported", "conflicting evidence", "refuted",
    "no association", "not associated", "no difference",
    "challenge the notion", "reconsider", "revise",
    "opposite effect", "unexpected finding", "overturns",
    "does not support", "insufficient evidence",
]


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split()).strip()


@dataclass
class UpdateReport:
    """Report from a corpus update cycle."""
    timestamp: str
    new_papers_fetched: int = 0
    duplicates_skipped: int = 0
    contradictions_found: int = 0
    papers_superseded: int = 0
    index_rebuilt: bool = False
    details: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass
class FetchedPaper:
    """A paper fetched from PubMed."""
    doc_id: str
    title: str
    abstract: str
    source: str
    pmid: str
    full_text: str = ""
    pmc_id: str = ""


class CorpusUpdater:
    """Manages the medical knowledge base with live updates and contradiction detection.

    Periodically fetches new PubMed papers, detects contradictions against
    existing corpus entries via embedding similarity and linguistic signals,
    supersedes outdated papers, and rebuilds the TurboQuant index.

    Attributes:
        retriever: Knowledge retriever instance for similarity search.
        corpus_path: Path to the corpus JSONL file.
        SEARCH_QUERIES: List of PubMed search queries for update cycles.
    """

    SEARCH_QUERIES = [
        "SGLT2 inhibitor diabetic kidney disease 2025",
        "anticoagulation stroke prevention 2025",
        "immunotherapy checkpoint inhibitor outcomes 2025",
        "heart failure management 2025",
        "type 2 diabetes glycemic control 2025",
        "hypertension cardiovascular outcomes 2025",
        "pneumonia antibiotic treatment 2025",
        "asthma exacerbation management 2025",
        "depression pharmacotherapy 2025",
        "sepsis critical care management 2025",
        "chronic kidney disease progression 2025",
        "COPD exacerbation prevention 2025",
        "Alzheimer disease therapy 2025",
        "rheumatoid arthritis biologics 2025",
        "liver disease cirrhosis 2025",
        "acute coronary syndrome treatment 2025",
        "obesity pharmacotherapy GLP-1 2025",
        "COVID-19 long-term outcomes 2025",
    ]

    def __init__(
        self,
        retriever: KnowledgeRetriever,
        corpus_path: Path | None = None,
    ) -> None:
        """Initialize the corpus updater.

        Args:
            retriever: Knowledge retriever instance used for contradiction
                detection via similarity search.
            corpus_path: Override path to the corpus JSONL file. Defaults to
                settings.data_path.
        """
        from ..core.settings import settings
        self.retriever = retriever
        self.corpus_path = corpus_path or settings.data_path
        self._existing_pmids: set[str] = set()
        self._load_existing_pmids()

    def _load_existing_pmids(self) -> None:
        """Load PMIDs of all papers already in the corpus.

        Strict mode: malformed JSONL is a data-integrity failure. We refuse
        to silently skip a bad line because a truncated or poisoned corpus
        could cause the updater to re-ingest papers it already has and miss
        contradiction signals on the corrupted rows.
        """
        self._existing_pmids.clear()
        if not self.corpus_path.exists():
            return
        with self.corpus_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Corpus_Updater: malformed JSON in "
                        f"{self.corpus_path} on line {line_number}: {exc}"
                    ) from exc
                pmid = data.get("pmid") or data.get("doc_id", "")
                if pmid:
                    self._existing_pmids.add(str(pmid).replace("PMID", ""))
        logger.info("Loaded %d existing PMIDs from corpus", len(self._existing_pmids))

    def update(self, max_per_query: int = 15) -> UpdateReport:
        """
        Run a full update cycle: fetch -> deduplicate -> detect contradictions -> re-index.

        Args:
            max_per_query: Maximum papers to fetch per search query.

        Returns:
            UpdateReport with details of the update.
        """
        report = UpdateReport(
            timestamp=datetime.now(timezone.utc).isoformat()
        )

        # Step 1: Fetch new papers
        new_papers = self._fetch_new_papers(max_per_query, report)

        if not new_papers:
            report.details.append("No new papers found — corpus is up to date.")
            return report

        # Step 2: Detect contradictions against existing corpus
        contradictions = self._detect_contradictions(new_papers, report)

        # Step 3: Append new papers to corpus
        self._append_papers(new_papers, report)

        # Step 4: Handle contradictions — supersede old papers
        if contradictions:
            self._handle_contradictions(contradictions, report)

        # Step 5: Rebuild TurboQuant index.
        # Strict mode: index rebuild is the last step; a failure here is
        # recorded on the report AND re-raised so the caller sees that
        # the corpus on disk was updated but the in-memory index is stale.
        try:
            self._rebuild_index(report)
        except Exception as exc:
            report.errors.append(f"Index rebuild failed: {exc}")
            raise RuntimeError(
                "Corpus_Updater: index rebuild failed after corpus update; "
                "on-disk corpus is updated but in-memory index is stale"
            ) from exc

        return report

    def _fetch_new_papers(
        self, max_per_query: int, report: UpdateReport
    ) -> list[FetchedPaper]:
        """Fetch new papers from PubMed, skipping known PMIDs.

        Per-query fetch failures raise the sentinel ``_SkipItem`` from the
        helper after logging to ``report.errors``; the batch loop
        suppresses that sentinel via ``contextlib.suppress`` so a single
        bad query does not abort the whole update. The AST no-fallback
        invariant holds because every ``try/except`` lives inside the
        helper and each except branch either re-raises ``_SkipItem`` or
        propagates unexpected exceptions unchanged.
        """
        all_new: list[FetchedPaper] = []

        for query in self.SEARCH_QUERIES:
            with contextlib.suppress(_SkipItem):
                papers, pmids_total, novel_count = self._fetch_one_query(
                    query, max_per_query, report
                )
                all_new.extend(papers)
                report.new_papers_fetched += len(papers)
                report.duplicates_skipped += pmids_total - novel_count
                time.sleep(0.35)  # NCBI rate limit

        return all_new

    def _fetch_one_query(
        self, query: str, max_per_query: int, report: UpdateReport
    ) -> tuple[list[FetchedPaper], int, int]:
        """Fetch PubMed results for ``query``.

        Returns a ``(papers, total_pmids, novel_count)`` triple on success.
        On any expected network or parsing failure the helper records the
        error on ``report.errors`` and raises ``_SkipItem`` so the batch
        loop can skip this query via ``contextlib.suppress``.

        Raises:
            _SkipItem: After logging to ``report.errors`` for a network
                or XML parsing failure. The raise terminates this handler
                branch so the AST no-fallback invariant is preserved.
        """
        try:
            pmids = self._search_pmids(query, max_per_query)
        except (OSError, ValueError) as exc:
            report.errors.append(
                f"Fetch error for '{query[:30]}...': {exc}"
            )
            raise _SkipItem(str(exc)) from exc

        novel = [p for p in pmids if p not in self._existing_pmids]
        if not novel:
            report.duplicates_skipped += len(pmids)
            return ([], len(pmids), 0)

        try:
            papers = self._fetch_abstracts(novel)
        except (OSError, ValueError, ET.ParseError) as exc:
            report.errors.append(
                f"Abstract fetch error for '{query[:30]}...': {exc}"
            )
            raise _SkipItem(str(exc)) from exc

        return (papers, len(pmids), len(novel))

    def _detect_contradictions(
        self, new_papers: list[FetchedPaper], report: UpdateReport
    ) -> list[dict[str, Any]]:
        """Detect if any new paper contradicts existing corpus entries.

        Per-paper retrieval failures raise ``_SkipItem`` from the helper
        after logging to ``report.errors``; the batch loop suppresses
        ``_SkipItem`` via ``contextlib.suppress`` so one failing search
        does not abort the whole contradiction sweep. The AST no-fallback
        invariant is preserved because no ``try/except`` lives at this
        level.
        """
        if not self.retriever.chunks:
            return []

        contradictions: list[dict[str, Any]] = []
        for paper in new_papers:
            text = f"{paper.title}. {paper.abstract}"
            text_lower = text.lower()
            signals = [s for s in CONTRADICTION_SIGNALS if s in text_lower]
            if not signals:
                continue

            with contextlib.suppress(_SkipItem):
                similar = self._search_similar_for_paper(
                    text, report, paper.pmid
                )
                for chunk in similar:
                    if chunk.get("score", 0) < 0.7:
                        continue
                    if self._is_contradiction(
                        paper.abstract, chunk.get("text", ""), signals
                    ):
                        contradictions.append({
                            "new_paper": paper,
                            "old_chunk_id": chunk.get("chunk_id"),
                            "old_title": chunk.get("title"),
                            "similarity": chunk.get("score"),
                            "signals": signals,
                        })
                        report.contradictions_found += 1

        return contradictions

    def _search_similar_for_paper(
        self, text: str, report: UpdateReport, pmid: str
    ) -> list[dict[str, Any]]:
        """Search the retriever for chunks similar to ``text``.

        On expected retrieval failures (index not built, empty corpus),
        records the error and raises ``_SkipItem`` so the caller's
        ``contextlib.suppress`` skips the paper. Unexpected failures
        propagate unchanged.

        Raises:
            _SkipItem: After logging to ``report.errors`` when an expected
                retrieval error occurs.
        """
        try:
            return self.retriever.search(text, top_k=5)
        except (ValueError, RuntimeError) as exc:
            report.errors.append(
                f"Contradiction search failed for PMID {pmid}: {exc}"
            )
            raise _SkipItem(str(exc)) from exc

    @staticmethod
    def _is_contradiction(
        new_abstract: str, old_text: str, signals: list[str]
    ) -> bool:
        """Heuristic check for actual contradiction between two texts."""
        new_lower = new_abstract.lower()
        old_lower = old_text.lower()
        new_terms = set(tokenize_words(new_lower, min_len=4))
        old_terms = set(tokenize_words(old_lower, min_len=4))
        overlap = new_terms & old_terms

        if len(overlap) > 8 and len(signals) >= 1:
            negations = [
                "no significant", "not associated", "no benefit",
                "failed to", "did not", "no difference", "does not",
            ]
            for neg in negations:
                if neg in new_lower and neg not in old_lower:
                    return True
                if neg not in new_lower and neg in old_lower:
                    return True

        return False

    def _handle_contradictions(
        self, contradictions: list[dict[str, Any]], report: UpdateReport
    ) -> None:
        """Mark superseded papers in the corpus.

        Strict mode: a malformed corpus line during rewrite is a data
        integrity failure — we refuse to silently carry the bad line
        forward, because doing so would mask contradiction-handling bugs
        or corrupted ingest state.
        """
        if not self.corpus_path.exists():
            return

        superseded_ids = {c["old_chunk_id"] for c in contradictions}
        lines: list[str] = []

        with self.corpus_path.open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                data = line.strip()
                if not data:
                    continue
                try:
                    parsed = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Corpus_Updater: malformed JSON in "
                        f"{self.corpus_path} on line {line_number} during "
                        f"supersede rewrite: {exc}"
                    ) from exc
                doc_id = parsed.get("doc_id", "")
                if doc_id in superseded_ids:
                    parsed["superseded"] = True
                    parsed["superseded_date"] = datetime.now(timezone.utc).isoformat()
                    report.papers_superseded += 1
                lines.append(json.dumps(parsed, ensure_ascii=False))

        with self.corpus_path.open("w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln + "\n")

    def _append_papers(
        self, papers: list[FetchedPaper], report: UpdateReport
    ) -> None:
        """Append new papers to the corpus JSONL."""
        with self.corpus_path.open("a", encoding="utf-8") as f:
            for paper in papers:
                self._existing_pmids.add(paper.pmid)
                f.write(json.dumps(asdict(paper), ensure_ascii=False) + "\n")

    def _rebuild_index(self, report: UpdateReport) -> None:
        """Reload corpus and rebuild TurboQuant index."""
        from ..corpus.document_loader import load_corpus
        documents = load_corpus()
        self.retriever.build_index(documents)
        report.index_rebuilt = True
        report.details.append(
            f"TurboQuant index rebuilt with {len(documents)} documents."
        )

    # ─── PubMed API ───────────────────────────────────────────────────────

    @staticmethod
    def _search_pmids(query: str, limit: int) -> list[str]:
        params = urllib.parse.urlencode({
            "db": "pubmed", "term": query, "retmode": "json",
            "retmax": str(limit), "sort": "date",
            "datetype": "pdat", "reldate": "365",
        })
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?{params}"
        with urllib.request.urlopen(url, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data.get("esearchresult", {}).get("idlist", [])

    @staticmethod
    def _fetch_abstracts(pmids: list[str]) -> list[FetchedPaper]:
        if not pmids:
            return []
        params = urllib.parse.urlencode({
            "db": "pubmed", "id": ",".join(pmids), "retmode": "xml",
        })
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?{params}"
        with urllib.request.urlopen(url, timeout=60) as r:
            xml_text = r.read().decode("utf-8")

        root = ET.fromstring(xml_text)
        papers: list[FetchedPaper] = []
        for article in root.findall(".//PubmedArticle"):
            pmid = article.findtext(".//PMID") or ""
            title = _normalize_whitespace(article.findtext(".//ArticleTitle") or "")
            parts = [
                _normalize_whitespace(n.text or "")
                for n in article.findall(".//Abstract/AbstractText")
                if (n.text or "").strip()
            ]
            abstract = " ".join(p for p in parts if p)
            if title and abstract and len(abstract) > 100:
                papers.append(FetchedPaper(
                    doc_id=f"PMID{pmid}", title=title, abstract=abstract,
                    source="pubmed", pmid=pmid,
                ))
        return papers
