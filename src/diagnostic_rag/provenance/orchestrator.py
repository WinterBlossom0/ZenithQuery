"""ExplainabilityOrchestrator — Facade over the 11-attributor Strategy subsystem.

The orchestrator iterates the 11 ``ExplainabilityAttributor`` strategies in
canonical registry order, times each invocation, records start/completion
events via an injected callback, translates any attributor exception into
a structured ``HTTPException(500)``, and returns
``(payloads_by_name, latencies_by_name)`` dicts keyed by registry name.

Invariants:
    * Exactly one ``INFO`` log line per successful attributor.
    * Exactly one ``ERROR`` log line per failed attributor, followed by
      ``raise`` — no silent swallow.
    * Any attributor failure becomes ``HTTPException(500, detail={...})``
      with ``component``, ``error_class``, and ``message`` keys.
    * On success, ``latency_ms`` and ``seed`` are appended to each payload
      dict so the HTTP response shape matches the pre-refactor byte-compat
      contract.
    * A ``WARNING`` log line is emitted exactly once when
      ``total_ms > 2 * budget`` where ``budget`` is 6000 ms for
      ``top_k <= 16`` and 12000 ms otherwise.

Dependencies:
    * diagnostic_rag.provenance._protocol — the Strategy protocol plus
      ``AttributorContext`` / ``AttributorReport`` dataclasses.
    * diagnostic_rag.provenance._registry — the canonical
      ``ATTRIBUTOR_NAMES`` tuple that defines the iteration order.
    * fastapi.HTTPException — the single exception type the orchestrator
      raises on attributor failure.

Example:
    >>> orch = ExplainabilityOrchestrator(attributors, record, logger)
    >>> payloads, latencies = orch.run_all(context)
    >>> assert set(payloads) == set(ATTRIBUTOR_NAMES)
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from fastapi import HTTPException

from ._protocol import AttributorContext, ExplainabilityAttributor
from ._registry import ATTRIBUTOR_NAMES


class ExplainabilityOrchestrator:
    """Facade that runs every attributor in registry order.

    Implements the Facade pattern — hides the 11 Strategy subsystems
    behind a single ``run_all`` entry point. The orchestrator owns the
    per-attributor timing, logging, and error-classification policy so
    individual attributors remain pure computation units that simply
    propagate exceptions.

    Thread-safety: not thread-safe. Intended to be called from one
    request handler at a time. The underlying attributors may share
    mutable state (torch caches, scipy NNLS state, embedding-engine
    queues) that is not guaranteed to be safe for concurrent use.

    Attributes:
        _attributors: Attributor instances in registry order (length 11).
        _record: Timeline-event callback; called as ``record(stage, msg)``.
        _logger: Logger used for INFO/ERROR/WARNING lines.
        _budget_16: Soft budget in ms when ``context.top_k <= 16``.
        _budget_32: Soft budget in ms when ``context.top_k > 16``.
    """

    def __init__(
        self,
        attributors: list[ExplainabilityAttributor],
        record: Callable[[str, str], None],
        logger: logging.Logger,
        *,
        budget_ms_top_k_16: float = 6000.0,
        budget_ms_top_k_32: float = 12000.0,
    ) -> None:
        """Initialize the orchestrator.

        Args:
            attributors: Strategy instances in registry order. Must be
                exactly ``len(ATTRIBUTOR_NAMES)`` long.
            record: Timeline-event callback. Called twice per attributor:
                once before invocation with ``"Starting <name>"`` and
                once after success with ``"<name> completed in Xms"``.
            logger: Logger used for one INFO line per success, one ERROR
                line per failure, and one WARNING line when the total
                latency exceeds twice the applicable budget.
            budget_ms_top_k_16: Soft latency budget in ms when
                ``context.top_k <= 16``. Default 6000 ms.
            budget_ms_top_k_32: Soft latency budget in ms when
                ``context.top_k > 16``. Default 12000 ms.

        Raises:
            ValueError: If ``len(attributors)`` does not equal
                ``len(ATTRIBUTOR_NAMES)``. The count mismatch is a
                programming error — the registry and the builder are
                the single source of truth for attributor ordering.
        """
        if len(attributors) != len(ATTRIBUTOR_NAMES):
            raise ValueError(
                f"ExplainabilityOrchestrator requires "
                f"{len(ATTRIBUTOR_NAMES)} attributors, got {len(attributors)}"
            )
        self._attributors = attributors
        self._record = record
        self._logger = logger
        self._budget_16 = budget_ms_top_k_16
        self._budget_32 = budget_ms_top_k_32

    def run_all(
        self, context: AttributorContext
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """Run every attributor in registry order.

        For each attributor:
            1. Emits a ``record(name, "Starting <name>")`` event.
            2. Measures wall-clock latency via ``time.perf_counter()``.
            3. On success: appends ``latency_ms`` and ``seed`` to the
               payload dict (byte-compat with the pre-refactor JSON
               shape), logs one INFO line, emits a
               ``record(name, "<name> completed in Xms")`` event.
            4. On failure: logs one ERROR line naming the attributor and
               the exception class, then raises
               ``HTTPException(500, detail={component, error_class, message})``.

        After all attributors complete, emits a WARNING log line iff
        the total latency exceeds twice the applicable budget.

        Args:
            context: The shared ``AttributorContext`` passed to every
                ``attributor.run(context)`` call.

        Returns:
            A tuple ``(payloads_by_name, latencies_by_name)``. The
            ``payloads_by_name`` dict has exactly the 11 keys in
            ``ATTRIBUTOR_NAMES``, each mapping to the corresponding
            payload dict augmented with ``latency_ms`` and ``seed``
            keys. The ``latencies_by_name`` dict has the same 11 keys
            mapping to per-attributor wall-clock latencies in ms.

        Raises:
            HTTPException: 500 with ``detail={"component": <name>,
                "error_class": <cls>, "message": <str(exc)>}`` when any
                attributor's ``run`` method raises.
        """
        payloads: dict[str, Any] = {}
        latencies: dict[str, float] = {}

        for name, attributor in zip(ATTRIBUTOR_NAMES, self._attributors):
            self._record(name, f"Starting {name}")
            t0 = time.perf_counter()
            try:
                report = attributor.run(context)
            except Exception as exc:
                # Strict-mode error classification: log once, then raise
                # a structured HTTP 500. No silent swallow. This is the
                # single boundary where attributor exceptions translate
                # to the HTTP surface.
                self._logger.error(
                    "explainability.%s failed: %s",
                    name,
                    type(exc).__name__,
                )
                raise HTTPException(
                    status_code=500,
                    detail={
                        "component": name,
                        "error_class": type(exc).__name__,
                        "message": str(exc),
                    },
                ) from exc

            measured_ms = (time.perf_counter() - t0) * 1000.0
            # Attributors that measure themselves (Shapley, IntegratedEvidence,
            # NNLS, TokenOcclusion, ParaphraseStability) expose a positive
            # ``report.latency_ms``; attributors that return 0.0 rely on the
            # orchestrator's measurement. Either way we pick the positive one.
            final_latency = (
                report.latency_ms if report.latency_ms > 0 else measured_ms
            )

            # Append latency_ms + seed to the payload dict so the response
            # JSON shape matches the pre-refactor byte-compat contract.
            payload_with_meta = dict(report.payload)
            payload_with_meta["latency_ms"] = final_latency
            payload_with_meta["seed"] = report.seed

            payloads[name] = payload_with_meta
            latencies[name] = final_latency

            self._logger.info(
                "explainability.%s ok latency_ms=%.2f", name, final_latency
            )
            self._record(name, f"{name} completed in {final_latency:.2f}ms")

        # Budget warning — single WARNING line when total exceeds 2x budget.
        total_ms = sum(latencies.values())
        budget = self._budget_16 if context.top_k <= 16 else self._budget_32
        if total_ms > 2 * budget:
            self._logger.warning(
                "explainability suite total_ms=%.2f exceeds 2x budget=%.2f",
                total_ms,
                budget,
            )

        return payloads, latencies
