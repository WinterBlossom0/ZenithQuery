"""DiagnoseService — ``/diagnose`` use case.

Implements the Service Layer pattern for the full diagnostic pipeline.
This service owns the canonical flow: router → memory agent →
retrieval → competing hypotheses → main-agent generation → factoid
verification → explainability orchestrator (Facade over 11 Strategy
attributors) → response assembly.

The service delegates every per-component resource lookup to the
composition-root ``Container`` and every trace/chat-history mutation
to the corresponding repositories. The route handler remains a thin
≤4-line adapter.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict
from typing import Any

from ...core.container import Container
from ...core.settings import settings
from ...provenance._protocol import AttributorContext
from ..schemas.diagnose import (
    ClarificationResponse,
    DiagnoseRequest,
    DiagnoseResponse,
    DirectAnswerResponse,
    RagNoResultsResponse,
)


class DiagnoseService:
    """Service Layer: orchestrates the full diagnostic pipeline.

    Implements the Service Layer pattern. Wraps the pre-refactor
    ``/diagnose`` flow exactly — same ordering, same branches, same
    response shape — but every component reference goes through
    ``self._c`` (the ``Container``), every trace mutation goes
    through the ``TraceRepository``, every chat-history mutation goes
    through the ``ChatHistoryRepository``, and the 11-attributor
    explainability suite is driven by the
    ``ExplainabilityOrchestrator`` Facade instead of the inline
    ``_run_explainability_suite`` helper.

    Pipeline (RAG branch):
        1. Router agent decides: direct / clarification / full RAG.
        2. Memory agent extracts clinical fields from the user turn
           before hypothesis + explainability consume the profile.
        3. Knowledge + episodic retrieval.
        4. Competing-hypothesis generation (H1 suspected, H2
           dangerous mimic).
        5. Main-agent generation with discriminative evidence.
        6. Factoid-level verification.
        7. Explainability orchestrator Facade (11 attributors).
        8. Session update + response assembly.

    Thread-safety:
        Not thread-safe. Rebinds ``orchestrator._record`` for the
        duration of the call, which is only safe when one request is
        in flight at a time. The single-worker FastAPI deployment
        serializes calls in practice.

    Attributes:
        _c: The composition-root ``Container`` instance used to
            access every shared component and repository.
    """

    def __init__(self, container: Container) -> None:
        """Initialize the service with the composition-root container.

        Args:
            container: The shared ``Container`` instance.
        """
        self._c = container

    @staticmethod
    def _format_prior_hypotheses(
        recent: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Format recent hypothesis snapshots for the main-agent prompt.

        Reverses the query order so the oldest snapshot appears first
        (chronological), and flattens each row into a compact dict the
        main agent can inject into its prompt.

        Args:
            recent: The raw rows from
                ``PatientSessionManager.recent_hypotheses``.

        Returns:
            A list of ``{"h1": {...}, "h2": {...}, "created_at": ...}``
            dicts in chronological order.
        """
        out: list[dict[str, Any]] = []
        for row in reversed(recent):
            out.append({
                "h1": {
                    "diagnosis": row["h1_diagnosis"],
                    "confidence": row["h1_confidence"],
                    "rationale": row["h1_rationale"],
                },
                "h2": {
                    "diagnosis": row["h2_diagnosis"],
                    "confidence": row["h2_confidence"],
                    "rationale": row["h2_rationale"],
                },
                "created_at": row["created_at"],
            })
        return out

    def run(
        self, request: DiagnoseRequest
    ) -> (
        DiagnoseResponse
        | DirectAnswerResponse
        | ClarificationResponse
        | RagNoResultsResponse
    ):
        """Execute the full diagnostic pipeline for one request.

        Args:
            request: The validated ``DiagnoseRequest``.

        Returns:
            One of four envelopes depending on the branch taken:
                * ``ClarificationResponse`` — router flagged the
                  query as too vague.
                * ``DirectAnswerResponse`` — router chose a
                  non-RAG direct answer.
                * ``RagNoResultsResponse`` — retrieval returned
                  zero chunks.
                * ``DiagnoseResponse`` — full RAG branch with
                  hypotheses, evidence, verification, and the
                  11-key explainability payload.

        Raises:
            HTTPException: 500 when any explainability attributor
                raises; the orchestrator Facade converts the
                underlying exception at its single boundary.
        """
        started = time.perf_counter()
        query_id = request.query_id or str(uuid.uuid4())
        session_id = request.session_id or str(uuid.uuid4())

        # Trace setup — authoritative state lives in the repository.
        self._c.trace_repository.create(
            query_id, request.query, request.session_id
        )

        def record(stage: str, message: str) -> None:
            """Append one timeline event to the active trace record.

            Args:
                stage: Stage name for the event.
                message: Human-readable event description.
            """
            elapsed = round((time.perf_counter() - started) * 1000, 2)
            self._c.trace_repository.record_event(
                query_id, stage, message, elapsed
            )

        history = self._c.chat_history_repository.get_recent(
            session_id, limit=10
        )
        recent_hypotheses = self._c.session_manager.recent_hypotheses(
            session_id, limit=10
        )

        sessions = self._c.session_manager
        knowledge = self._c.knowledge_retriever
        episodic = self._c.episodic_retriever
        hypothesis = self._c.hypothesis_engine

        # Step 1: Router decides (with history so follow-ups skip clarification)
        router = self._c.router_agent
        record("router", "Calling router agent")
        route = router.decide(request.query, chat_history=history)
        record("router", f"Router selected call_rag={route['call_rag']}")

        # NOTE: The chat_history_repository now persists to SQLite
        # internally (via PatientSessionManager). We DO NOT also call
        # sessions.update_from_turn(role, content) — that would double-insert.
        # sessions.update_from_turn is still used where ``extracted`` data
        # is being attached, which is a different path.

        if route.get("needs_clarification"):
            record(
                "clarification",
                "Router requested more detail before proceeding",
            )
            answer = route.get(
                "clarifying_question"
            ) or router.ask_clarifying_question(request.query)

            # Strict mode: provisioning handled via no-raise helper on the
            # session manager.
            session_id, profile = sessions.get_or_create_profile(session_id)

            # Persist user + assistant turns once via the repository
            # (which delegates to sessions.update_from_turn under the hood).
            self._c.chat_history_repository.append(
                session_id, "user", request.query
            )
            self._c.chat_history_repository.append(
                session_id, "assistant", answer
            )

            self._c.trace_repository.set_status(query_id, "complete")
            record("complete", "Clarification question returned")

            return ClarificationResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer=answer,
                route="clarification",
                needs_clarification=True,
                performance={
                    "total_latency_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    )
                },
            )

        # Direct answer (no RAG needed)
        if not route["call_rag"]:
            record("answer", "Generating direct answer")
            answer = router.answer_direct(request.query)

            # Strict mode: provisioning via no-raise helper.
            session_id, profile = sessions.get_or_create_profile(session_id)

            self._c.chat_history_repository.append(
                session_id, "user", request.query
            )
            self._c.chat_history_repository.append(
                session_id, "assistant", answer
            )

            self._c.trace_repository.set_status(query_id, "complete")
            record("complete", "Direct path completed")

            return DirectAnswerResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer=answer,
                route="direct",
                performance={
                    "total_latency_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    )
                },
            )

        # RAG needed — full pipeline
        # Strict mode: provisioning via no-raise helper (see above).
        session_id, profile = sessions.get_or_create_profile(session_id)

        # Persist the user turn once via the repository.
        self._c.chat_history_repository.append(
            session_id, "user", request.query
        )

        # Step 1.5: Memory Agent extracts clinical fields (symptoms,
        # meds, allergies) from the user turn BEFORE hypothesis +
        # explainability consume the profile. Running memory
        # extraction here means profile.symptoms is populated on the
        # first turn, preventing SymptomImportanceExplainer from
        # seeing an empty list and raising.
        record("memory", "Extracting clinical fields from the user turn")
        memory_agent = self._c.memory_agent
        memory_decision = memory_agent.decide_updates(
            request.query,
            history,
            {
                "age": profile.age,
                "sex": profile.sex,
                "symptoms": profile.symptoms,
            },
        )
        if memory_decision["update_profile"]:
            extracted = {
                field: memory_decision.get(field, "")
                for field in memory_decision.get("extract_fields", [])
            }
            sessions.apply_extracted_fields(session_id, extracted)
            # Re-read the profile so downstream steps see the merged fields.
            profile = sessions.get_profile(session_id)

        # Step 2: Retrieval
        record("retrieval", "Searching knowledge base and episodic memory")
        knowledge_results = knowledge.search(
            request.query, top_k=request.top_k
        )
        episodic_results = episodic.search(
            request.query, top_k=request.episodic_top_k
        )
        record(
            "retrieval",
            f"Retrieved {len(knowledge_results)} knowledge chunks "
            f"and {len(episodic_results)} episodic cases",
        )

        if not knowledge_results:
            self._c.trace_repository.set_status(query_id, "complete")
            record("complete", "No relevant knowledge found")
            return RagNoResultsResponse(
                query_id=query_id,
                session_id=session_id,
                query=request.query,
                answer="No relevant medical information found.",
                route="rag_no_results",
                performance={
                    "total_latency_ms": round(
                        (time.perf_counter() - started) * 1000, 2
                    )
                },
            )

        # Step 3: Generate hypotheses (with normal chunks)
        record(
            "hypothesis",
            "Generating suspected diagnosis and dangerous mimic",
        )
        patient_context = {
            "age": profile.age,
            "sex": profile.sex,
            "symptoms": profile.symptoms,
            "medications": profile.medications,
            "allergies": profile.allergies,
            "medical_history": profile.medical_history,
        }

        hypothesis_result = hypothesis.run(
            query=request.query,
            symptoms=profile.symptoms,
            retrieved_chunks=knowledge_results,
            patient_context=patient_context,
            episodic_cases=episodic_results,
        )
        record(
            "hypothesis",
            f"H1={hypothesis_result.suspected.diagnosis}; "
            f"H2={hypothesis_result.dangerous_mimic.diagnosis}",
        )

        # Populate trace with hypothesis data so /explain can return it.
        self._c.trace_repository.set_hypotheses(
            query_id,
            {
                "suspected": asdict(hypothesis_result.suspected),
                "dangerous_mimic": asdict(hypothesis_result.dangerous_mimic),
            },
        )

        # Persist the hypothesis snapshot so follow-up turns can reason
        # contrastively against the prior working theory.
        sessions.append_hypothesis(
            session_id,
            h1_diagnosis=hypothesis_result.suspected.diagnosis,
            h1_confidence=hypothesis_result.suspected.confidence,
            h1_rationale=hypothesis_result.suspected.rationale or "",
            h2_diagnosis=hypothesis_result.dangerous_mimic.diagnosis,
            h2_confidence=hypothesis_result.dangerous_mimic.confidence,
            h2_rationale=hypothesis_result.dangerous_mimic.rationale or "",
        )

        # Step 4: Main Agent generates diagnostic response.
        # Inject recent hypotheses so the model has the working theory
        # from prior turns (continuity across the session).
        record("generation", "Running main diagnostic agent")
        main_agent = self._c.main_agent
        prior_hypotheses_context = self._format_prior_hypotheses(
            recent_hypotheses
        )
        llm_result = main_agent.diagnose(
            query=request.query,
            patient_context=patient_context,
            hypothesis_h1=asdict(hypothesis_result.suspected),
            hypothesis_h2=asdict(hypothesis_result.dangerous_mimic),
            discriminative_evidence=[
                {
                    "chunk_id": d.chunk_id,
                    "title": d.title,
                    "text": d.text,
                    "discriminative_score": d.discriminative_score,
                }
                for d in hypothesis_result.discriminative_documents
            ],
            episodic_cases=episodic_results,
            chat_history=history,
            prior_hypotheses=prior_hypotheses_context,
            max_tokens=settings.max_tokens,
        )
        answer = llm_result["answer"]
        record("generation", "Main agent response generated")

        turbo_stats: dict[str, Any] = {}
        pkv = llm_result.get("past_key_values")
        if pkv is not None:
            turbo_stats = main_agent.engine.compress_kv_cache(pkv)
            if turbo_stats.get("status") != "turbo_quant_disabled":
                record(
                    "kv_compression",
                    f"TurboQuant {turbo_stats.get('compression_ratio', 0):.1f}x "
                    f"({turbo_stats.get('compressed_vectors', 0)} vectors, "
                    f"{turbo_stats.get('original_kv_bytes', 0):.2f}MB → "
                    f"{turbo_stats.get('compressed_kv_bytes', 0):.2f}MB)",
                )

        # Step 4.5: Verify answer through factoid decomposition
        record("verification", "Verifying answer at factoid level")
        factoid_verifier = self._c.factoid_verifier
        factoid_verification = factoid_verifier.verify_answer(
            answer, knowledge_results
        )
        record(
            "verification",
            f"Factoid grounding={factoid_verification.grounding_rate:.2f}",
        )

        # Step 4.55: Grounding metric — Jaccard overlap of medical terms
        # between the answer and top K/8 evidence chunks.
        record("grounding", "Computing Jaccard grounding metric")
        from ...provenance.grounding_metric import GroundingMetric
        grounding_metric = GroundingMetric(self._c.llm_engine)
        grounding_result = grounding_metric.compute(
            answer=answer,
            chunks=knowledge_results,
            top_k=request.top_k,
        )
        record(
            "grounding",
            f"Grounding score={grounding_result.score:.3f} "
            f"(unigram={grounding_result.unigram_jaccard:.3f}, "
            f"numeric={grounding_result.numeric_jaccard:.3f})",
        )

        # Step 4.6: Credibility metric — cross-quartile divergence.
        # Generates 3 alternate answers from progressively worse evidence
        # and measures how much the primary answer diverges from them.
        record("credibility", "Computing cross-quartile credibility")
        from ...provenance.credibility_metric import CredibilityMetric
        credibility_metric = CredibilityMetric(self._c.llm_engine)
        credibility_result = credibility_metric.compute(
            query=request.query,
            answer1=answer,
            chunks=knowledge_results,
            top_k=request.top_k,
            patient_context=patient_context,
        )
        record(
            "credibility",
            f"Credibility xscore={credibility_result.xscore:.3f} "
            f"(g1={credibility_result.g1:.3f}, g2={credibility_result.g2:.3f}, "
            f"g3={credibility_result.g3:.3f}, g4={credibility_result.g4:.3f})",
        )

        # Step 4.6: Explainability Suite (11 attributors) via Facade.
        # The orchestrator's _record callback is rebound per-request
        # so timeline events land on the correct TraceRecord (design
        # §6.1 footnote).
        context = AttributorContext(
            query=request.query,
            answer=answer,
            chunks=knowledge_results,
            profile=profile,
            hypothesis_result=hypothesis_result,
            seed=request.seed,
            top_k=request.top_k,
        )
        orchestrator = self._c.explainability_orchestrator
        orchestrator._record = record  # per-request binding
        explainability, explain_latencies = orchestrator.run_all(context)

        # Store explainability in trace so /explain can return it.
        self._c.trace_repository.set_explainability(
            query_id, explainability
        )

        sessions.add_differential(
            session_id,
            hypothesis_result.suspected.diagnosis,
            hypothesis_result.suspected.confidence,
        )
        sessions.add_differential(
            session_id,
            hypothesis_result.dangerous_mimic.diagnosis,
            hypothesis_result.dangerous_mimic.confidence,
        )

        # Persist the assistant turn once via the repository.
        self._c.chat_history_repository.append(
            session_id, "assistant", answer
        )

        elapsed_ms = (time.perf_counter() - started) * 1000
        self._c.trace_repository.set_status(query_id, "complete")
        record("complete", "Diagnostic pipeline completed")

        return DiagnoseResponse(
            query_id=query_id,
            session_id=session_id,
            query=request.query,
            answer=answer,
            route="rag",
            hypotheses={
                "suspected": asdict(hypothesis_result.suspected),
                "dangerous_mimic": asdict(hypothesis_result.dangerous_mimic),
            },
            evidence={
                "knowledge_base": knowledge_results,
                "episodic_cases": episodic_results,
            },
            verification={
                "factoid_level": {
                    "summary_confidence": (
                        factoid_verification.summary_confidence
                    ),
                    "grounding_rate": factoid_verification.grounding_rate,
                    "factoid_count": len(factoid_verification.factoids),
                    "factoids": [
                        {
                            "text": f.text[:150],
                            "confidence_tier": f.confidence_tier,
                            "similarity_score": f.similarity_score,
                        }
                        for f in factoid_verification.factoids
                    ],
                },
                "grounding_metric": {
                    "score": grounding_result.score,
                    "unigram_jaccard": grounding_result.unigram_jaccard,
                    "numeric_jaccard": grounding_result.numeric_jaccard,
                    "answer_term_count": grounding_result.answer_term_count,
                    "chunk_term_count": grounding_result.chunk_term_count,
                    "top_chunk_count": grounding_result.top_chunk_count,
                },
                "credibility": {
                    "xscore": credibility_result.xscore,
                    "g1": credibility_result.g1,
                    "g2": credibility_result.g2,
                    "g3": credibility_result.g3,
                    "g4": credibility_result.g4,
                },
            },
            explainability=explainability,
            patient_profile={
                "age": profile.age,
                "sex": profile.sex,
                "symptoms": profile.symptoms,
            },
            memory_update=memory_decision,
            performance={
                "total_latency_ms": round(elapsed_ms, 2),
                "router_reason": route["reason"],
                "turbo_quant": turbo_stats,
                "explainability_latency_ms": round(
                    sum(explain_latencies.values()), 2
                ),
            },
        )
