"""ExplainabilityAttributor Strategy protocol.

Defines the structural contract that every one of the 11 attributors satisfies,
plus the frozen dataclasses that carry inputs (AttributorContext) and outputs
(AttributorReport) across the Strategy boundary.

Invariants:
    * AttributorContext and AttributorReport are frozen — never mutated.
    * Concrete attributors conform structurally; no inheritance required.
    * `run` must propagate its own exceptions unchanged so the orchestrator
      can classify failures.

Dependencies:
    * diagnostic_rag.hypothesis.competing_engine.HypothesisResult — carried
      in the context so attributors can read the suspected and dangerous
      mimic diagnoses without re-running hypothesis generation.
    * diagnostic_rag.session.patient_session.PatientProfile — carried in the
      context so attributors can consume patient demographics and symptom
      lists directly.

Example:
    >>> report = ShapleyAttributor(engine).run(ctx)
    >>> assert isinstance(report, AttributorReport)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from ..hypothesis.competing_engine import HypothesisResult
from ..session.patient_session import PatientProfile


@dataclass(frozen=True)
class AttributorContext:
    """Frozen input bundle passed to every attributor's run() method.

    Implements the Strategy pattern input contract for the
    ExplainabilityAttributor Protocol. The dataclass is frozen so concrete
    attributors can rely on an immutable snapshot of the request state.

    Attributes:
        query: The original user query string.
        answer: The generated answer to attribute.
        chunks: Retrieved knowledge-base chunks. Each chunk is a dict with
            at minimum the keys ``chunk_id``, ``title``, ``text``, and
            ``score``.
        profile: The patient profile at call time.
        hypothesis_result: The competing-hypothesis engine's output for
            this query.
        seed: Deterministic RNG seed for reproducible attributors.
        top_k: Number of chunks used for retrieval (drives budget
            selection inside some attributors).
    """

    query: str
    answer: str
    chunks: list[dict[str, Any]]
    profile: PatientProfile
    hypothesis_result: HypothesisResult
    seed: int
    top_k: int


@dataclass(frozen=True)
class AttributorReport:
    """Frozen output bundle returned by every attributor's run() method.

    Implements the Strategy pattern output contract for the
    ExplainabilityAttributor Protocol. The dataclass is frozen so the
    orchestrator can freely stash the report in response payloads without
    worrying about mutation.

    Attributes:
        name: Registry name (must equal one of ATTRIBUTOR_NAMES).
        payload: Serializable dict rendered into the HTTP response body
            as-is. The orchestrator appends ``latency_ms`` and ``seed``
            keys to preserve byte-compat with the pre-refactor JSON
            shape.
        latency_ms: Wall-clock cost of this attributor in milliseconds.
            Attributors that do not time themselves return 0.0 here and
            let the orchestrator supply the measurement.
        seed: The RNG seed used, or ``None`` for deterministic
            attributors that do not consume a seed.
    """

    name: str
    payload: dict[str, Any]
    latency_ms: float
    seed: int | None


@runtime_checkable
class ExplainabilityAttributor(Protocol):
    """Strategy protocol for explainability attributors.

    Implements the Strategy pattern: concrete attributor classes conform
    structurally by defining ``run(context) -> AttributorReport``. No
    inheritance is required; the protocol is marked
    ``@runtime_checkable`` so test code can assert conformance via
    ``isinstance``.

    Thread-safety: the protocol itself imposes no concurrency contract.
    Concrete attributors may share mutable state such as embedding caches
    that is not guaranteed to be safe for concurrent use; callers should
    serialize ``run`` invocations unless the specific attributor
    documents otherwise.
    """

    def run(self, context: AttributorContext) -> AttributorReport:
        """Execute the attribution strategy and return a report.

        Args:
            context: The shared input bundle for this attribution run.

        Returns:
            An ``AttributorReport`` containing the attributor's name,
            serialized payload, latency, and seed.
        """
        ...
