"""CorpusService — ``/corpus/*`` use cases.

Implements the Service Layer pattern for corpus maintenance. Wraps the
``CorpusUpdater`` and the ``KnowledgeRetriever`` behind two typed
methods (``update``, ``stats``) so the FastAPI adapters stay thin.
"""

from __future__ import annotations

from ...core.container import Container
from ...core.settings import settings
from ...corpus.corpus_updater import CorpusUpdater
from ..schemas.corpus import (
    CorpusStatsResponse,
    CorpusUpdateRequest,
    CorpusUpdateResponse,
)


class CorpusService:
    """Service Layer: knowledge-corpus maintenance.

    Implements the Service Layer pattern. Encapsulates the two corpus
    use cases — fetching new PubMed papers and rebuilding the
    TurboQuant index (``update``) and returning corpus-size metadata
    (``stats``).

    Thread-safety:
        Not thread-safe. ``update`` mutates on-disk state (the corpus
        JSONL and the TurboQuant index) and must be called from a
        single worker at a time.

    Attributes:
        _c: The composition-root ``Container`` instance used to access
            the shared ``KnowledgeRetriever``.
    """

    def __init__(self, container: Container) -> None:
        """Initialize the service with the composition-root container.

        Args:
            container: The shared ``Container`` instance.
        """
        self._c = container

    def update(
        self, request: CorpusUpdateRequest | None
    ) -> CorpusUpdateResponse:
        """Fetch new PubMed papers and rebuild the TurboQuant index.

        Constructs a fresh ``CorpusUpdater`` bound to the shared
        knowledge retriever and runs one update cycle. The returned
        ``UpdateReport`` is flattened into the response envelope.

        Args:
            request: Optional ``CorpusUpdateRequest`` controlling the
                per-query fetch cap. When ``None``, the default
                ``max_per_query=15`` is used.

        Returns:
            A ``CorpusUpdateResponse`` with fetch counts, duplicate
            counts, contradiction counts, superseded counts, the
            index-rebuild flag, details, errors, and the ISO
            timestamp of the cycle.
        """
        max_per_query = request.max_per_query if request else 15
        updater = CorpusUpdater(self._c.knowledge_retriever)
        report = updater.update(max_per_query=max_per_query)
        return CorpusUpdateResponse(
            new_papers=report.new_papers_fetched,
            duplicates_skipped=report.duplicates_skipped,
            contradictions_found=report.contradictions_found,
            papers_superseded=report.papers_superseded,
            index_rebuilt=report.index_rebuilt,
            details=report.details,
            errors=report.errors,
            timestamp=report.timestamp,
        )

    def stats(self) -> CorpusStatsResponse:
        """Return corpus size and index metadata.

        Returns:
            A ``CorpusStatsResponse`` containing the total document
            count, total chunk count, embedding dimensionality, and
            the configured corpus-file path.
        """
        knowledge = self._c.knowledge_retriever
        return CorpusStatsResponse(
            total_documents=len(knowledge.documents),
            total_chunks=len(knowledge.chunks),
            embedding_dim=knowledge.embedding_dim,
            corpus_path=str(settings.data_path),
        )
