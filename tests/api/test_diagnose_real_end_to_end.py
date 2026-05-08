"""REAL LLM End-to-End Tests: /diagnose + /explain with full explainability suite.

Tasks 14.3–14.6: Validates the complete diagnostic pipeline using real LLM,
real embedding engine, and real knowledge retriever — NO mocks.

These tests are slow (potentially minutes) because they run the full pipeline
including all 11 explainability attributors with real model inference.

Marked with @pytest.mark.real_llm — skip via SKIP_REAL_LLM=1 env var.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.diagnostic_rag.api.server import _container, app
from src.diagnostic_rag.provenance.paraphrase_stability import ParaphraseStabilityAnalyzer


# ─── Constants ────────────────────────────────────────────────────────────────

CLINICAL_QUERY = (
    "62-year-old with sudden pleuritic chest pain, tachycardia, "
    "and a D-dimer of 2800; what is the most likely diagnosis?"
)

EXPECTED_EXPLAINABILITY_KEYS = {
    "shapley",
    "integrated_evidence",
    "nnls_decomposition",
    "token_occlusion",
    "paraphrase_stability",
    "symptom_importance",
    "contrastive_alignment",
    "evidence_consensus",
    "perturbation",
    "source_attribution",
    "counterfactual_retrieval",
}

OUTPUT_DIR = Path("tests/outputs")
OUTPUT_FILE = OUTPUT_DIR / "explainability_sample.txt"


# ─── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def client():
    """FastAPI test client with real dependencies (no mocks)."""
    _container.trace_repository._store.clear()
    return TestClient(app)


# ─── Task 14.3: End-to-end real /diagnose RAG test ───────────────────────────


@pytest.mark.real_llm
def test_diagnose_real_rag_end_to_end(
    client,
    real_llm_engine,
    real_embedding_engine,
    real_knowledge_retriever,
):
    """End-to-end real /diagnose RAG test producing a real 11-key explainability object.

    Validates: Requirements 9.1, 9.2, 9.5, 13.3
    Properties: P9
    """
    # POST a real clinical query
    response = client.post(
        "/diagnose",
        json={
            "query": CLINICAL_QUERY,
            "top_k": 16,
            "seed": 0,
        },
    )

    assert response.status_code == 200, f"Expected 200, got {response.status_code}: {response.text}"
    data = response.json()

    # Assert RAG route was selected
    assert data["route"] == "rag", f"Expected route='rag', got route='{data['route']}'"

    # Assert explainability has all 11 keys
    explainability = data["explainability"]
    assert set(explainability.keys()) == EXPECTED_EXPLAINABILITY_KEYS, (
        f"Missing keys: {EXPECTED_EXPLAINABILITY_KEYS - set(explainability.keys())}; "
        f"Extra keys: {set(explainability.keys()) - EXPECTED_EXPLAINABILITY_KEYS}"
    )

    # Assert every latency_ms is positive
    for key in EXPECTED_EXPLAINABILITY_KEYS:
        latency = explainability[key]["latency_ms"]
        assert latency > 0, f"explainability['{key}']['latency_ms'] = {latency} (expected > 0)"

    # ─── Print summary (visible with pytest -s) ──────────────────────────────
    answer = data["answer"]
    print(f"\n{'='*80}")
    print(f"[REAL LLM] Answer:\n{answer[:500]}")
    print(f"\n[REAL LLM] Top-3 Shapley chunks:")
    shapley_chunks = sorted(
        explainability["shapley"]["chunks"],
        key=lambda c: abs(c["shapley_value"]),
        reverse=True,
    )[:3]
    for i, chunk in enumerate(shapley_chunks, 1):
        print(f"  {i}. chunk_id={chunk['chunk_id']}, shapley_value={chunk['shapley_value']:.6f}")

    paraphrases = explainability["paraphrase_stability"].get("paraphrases", [])
    if paraphrases:
        print(f"\n[REAL LLM] First paraphrase: {paraphrases[0]['paraphrase_text']}")
    print(f"{'='*80}\n")

    # ─── Write output file ────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("=" * 80)
    lines.append("REAL LLM END-TO-END EXPLAINABILITY SAMPLE")
    lines.append("=" * 80)
    lines.append("")
    lines.append(f"Query: {CLINICAL_QUERY}")
    lines.append("")
    lines.append("--- Answer ---")
    lines.append(answer)
    lines.append("")
    lines.append("--- Hypotheses ---")
    lines.append(f"Suspected: {data['hypotheses']['suspected']['diagnosis']}")
    lines.append(f"Dangerous Mimic: {data['hypotheses']['dangerous_mimic']['diagnosis']}")
    lines.append("")
    lines.append("--- Paraphrase Stability: Paraphrases ---")
    for i, p in enumerate(paraphrases):
        lines.append(f"  [{i+1}] {p['paraphrase_text']}")
    lines.append("")
    lines.append("--- Latency (ms) per Attributor ---")
    for key in sorted(EXPECTED_EXPLAINABILITY_KEYS):
        lines.append(f"  {key}: {explainability[key]['latency_ms']:.2f} ms")
    lines.append("")

    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")


# ─── Task 14.4: Real paraphrase generation transcript capture ────────────────


@pytest.mark.real_llm
def test_paraphrase_stability_real_transcript(
    real_llm_engine,
    real_knowledge_retriever,
):
    """Real paraphrase generation transcript capture — direct analyzer invocation.

    Validates: Requirements 8.1, 8.2, 8.8, 14.2
    Properties: P6
    """
    analyzer = ParaphraseStabilityAnalyzer(
        llm_engine=real_llm_engine,
        knowledge_retriever=real_knowledge_retriever,
    )

    # Get baseline chunk IDs from a real retrieval
    baseline_results = real_knowledge_retriever.search(CLINICAL_QUERY, top_k=16)
    baseline_chunk_ids = [r["chunk_id"] for r in baseline_results]

    # First call
    report_1 = analyzer.attribute(
        CLINICAL_QUERY,
        baseline_chunk_ids=baseline_chunk_ids,
        top_k=16,
        paraphrase_count=3,
        seed=0,
    )

    # Assert paraphrases are non-empty strings
    assert len(report_1.paraphrases) >= 2, (
        f"Expected at least 2 paraphrases, got {len(report_1.paraphrases)}"
    )
    for p in report_1.paraphrases:
        assert isinstance(p.paraphrase_text, str)
        assert len(p.paraphrase_text.strip()) > 0, "Paraphrase text is empty"

    # Second call with same seed — should be stable (deterministic)
    report_2 = analyzer.attribute(
        CLINICAL_QUERY,
        baseline_chunk_ids=baseline_chunk_ids,
        top_k=16,
        paraphrase_count=3,
        seed=0,
    )

    # Assert stability: same paraphrase texts under same seed
    for p1, p2 in zip(report_1.paraphrases, report_2.paraphrases):
        assert p1.paraphrase_text == p2.paraphrase_text, (
            f"Paraphrase not stable under same seed:\n"
            f"  Run 1: {p1.paraphrase_text}\n"
            f"  Run 2: {p2.paraphrase_text}"
        )

    # ─── Append to output file ────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("")
    lines.append("--- Paraphrases (real LLM, seed=0) ---")
    for i, p in enumerate(report_1.paraphrases):
        lines.append(f"  [{i+1}] Text: {p.paraphrase_text}")
        lines.append(f"       Jaccard: {p.jaccard:.6f}")
        lines.append(f"       Kendall-tau: {p.kendall_tau:.6f}")
    lines.append(f"  Retrieval Stability Score: {report_1.retrieval_stability_score:.6f}")
    lines.append(f"  Mean Jaccard: {report_1.mean_jaccard:.6f}")
    lines.append(f"  Mean Kendall-tau: {report_1.mean_kendall_tau:.6f}")
    lines.append("")

    # Append (don't overwrite — test_diagnose_real_rag_end_to_end writes first)
    with OUTPUT_FILE.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ─── Task 14.5: Performance budget assertion ─────────────────────────────────


@pytest.mark.real_llm
def test_performance_budget_within_2x(
    client,
    real_llm_engine,
    real_embedding_engine,
    real_knowledge_retriever,
):
    """Performance budget assertion: explainability_latency_ms < 2 * 6000 for top_k=16.

    Validates: Requirements 13.1, 13.3, 13.4
    """
    response = client.post(
        "/diagnose",
        json={
            "query": CLINICAL_QUERY,
            "top_k": 16,
            "seed": 42,
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Only check budget for RAG route
    if data["route"] != "rag":
        pytest.skip("Route was not 'rag'; cannot check explainability budget")

    explainability_latency_ms = data["performance"]["explainability_latency_ms"]
    budget_2x = 2 * 6000  # 12000 ms

    assert explainability_latency_ms < budget_2x, (
        f"Explainability latency {explainability_latency_ms:.2f} ms exceeds "
        f"2× budget ({budget_2x} ms) for top_k=16"
    )

    print(
        f"\n[PERFORMANCE] explainability_latency_ms = {explainability_latency_ms:.2f} ms "
        f"(budget 2×: {budget_2x} ms)"
    )


# ─── Task 14.6: TRACE_STORE round-trip via /explain ──────────────────────────


@pytest.mark.real_llm
def test_trace_store_round_trip_via_explain(
    client,
    real_llm_engine,
    real_embedding_engine,
    real_knowledge_retriever,
):
    """TRACE_STORE round-trip: /diagnose → /explain deep-equality and timeline check.

    Validates: Requirements 9.1, 12.5, 15.3
    """
    # Step 1: POST /diagnose to obtain a query_id
    response = client.post(
        "/diagnose",
        json={
            "query": CLINICAL_QUERY,
            "top_k": 16,
            "seed": 7,
        },
    )

    assert response.status_code == 200
    diagnose_data = response.json()
    assert diagnose_data["route"] == "rag"

    query_id = diagnose_data["query_id"]
    diagnose_explainability = diagnose_data["explainability"]

    # Step 2: POST /explain with that query_id
    explain_response = client.post("/explain", json={"query_id": query_id})
    assert explain_response.status_code == 200
    explain_data = explain_response.json()

    # Assert the returned explainability object equals the one from /diagnose (deep-equal)
    assert explain_data["explainability"] == diagnose_explainability, (
        "Explainability from /explain does not match /diagnose response"
    )

    # Assert timeline contains start+completion entries for each of the 11 attributor names
    timeline = explain_data["timeline"]
    timeline_stages = [entry["stage"] for entry in timeline]

    # The 11 attributor names as they appear in timeline stages
    attributor_names = [
        "shapley",
        "integrated_evidence",
        "nnls_decomposition",
        "token_occlusion",
        "paraphrase_stability",
        "symptom_importance",
        "contrastive_alignment",
        "evidence_consensus",
        "perturbation",
        "source_attribution",
        "counterfactual_retrieval",
    ]

    for name in attributor_names:
        # Each attributor should have at least a start and completion entry
        entries_for_name = [e for e in timeline if e["stage"] == name]
        assert len(entries_for_name) >= 2, (
            f"Expected at least 2 timeline entries (start+completion) for '{name}', "
            f"got {len(entries_for_name)}: {entries_for_name}"
        )

        # Verify one entry is "Starting ..." and one is "... completed ..."
        messages = [e["message"] for e in entries_for_name]
        has_start = any("Starting" in m or "starting" in m.lower() for m in messages)
        has_completion = any("completed" in m or "ok" in m.lower() for m in messages)
        assert has_start, (
            f"No start entry found for '{name}' in timeline. Messages: {messages}"
        )
        assert has_completion, (
            f"No completion entry found for '{name}' in timeline. Messages: {messages}"
        )

    print(f"\n[TRACE ROUND-TRIP] query_id={query_id}")
    print(f"[TRACE ROUND-TRIP] Timeline has {len(timeline)} entries covering all 11 attributors")
