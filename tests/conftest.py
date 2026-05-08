"""
Test fixtures and configuration for DiagnosticRAG test suite.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "real_llm: marks tests that require real LLM/embedding engines (skip with SKIP_REAL_LLM=1)",
    )


def pytest_collection_modifyitems(config, items):
    if os.environ.get("SKIP_REAL_LLM") == "1":
        skip_real = pytest.mark.skip(reason="SKIP_REAL_LLM=1 set")
        for item in items:
            if "real_llm" in item.keywords:
                item.add_marker(skip_real)


@pytest.fixture
def tmp_dir():
    """Provide a temporary directory for test artifacts."""
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def sample_corpus_path(tmp_dir):
    """Create a minimal test corpus."""
    import json

    corpus_path = tmp_dir / "test_corpus.jsonl"
    papers = [
        {
            "doc_id": "PMID001",
            "title": "SGLT2 Inhibitors in Diabetic Kidney Disease",
            "abstract": "Sodium-glucose cotransporter 2 (SGLT2) inhibitors have shown significant renoprotective effects in patients with diabetic kidney disease. A randomized controlled trial demonstrated that dapagliflozin reduced the composite outcome of sustained decline in eGFR, end-stage kidney disease, or death from renal causes by 39% compared to placebo.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "001",
            "pmc_id": "",
        },
        {
            "doc_id": "PMID002",
            "title": "Chest Pain Differential Diagnosis in Emergency Settings",
            "abstract": "Acute chest pain is one of the most common presentations in the emergency department. The differential diagnosis includes acute coronary syndrome, aortic dissection, pulmonary embolism, tension pneumothorax, and pericarditis. Aortic dissection, while rare, carries a mortality rate of 1-2% per hour if untreated and requires immediate surgical consultation. Key distinguishing features include tearing chest pain radiating to the back and blood pressure differential between arms.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "002",
            "pmc_id": "",
        },
        {
            "doc_id": "PMID003",
            "title": "Pulmonary Embolism: Diagnosis and Management",
            "abstract": "Pulmonary embolism (PE) remains a significant cause of cardiovascular morbidity and mortality. D-dimer testing combined with clinical probability assessment using the Wells criteria provides an effective initial evaluation strategy. CT pulmonary angiography (CTPA) is the gold standard diagnostic test. Treatment includes anticoagulation with heparin followed by oral anticoagulants. Massive PE with hemodynamic instability may require systemic thrombolysis or surgical embolectomy.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "003",
            "pmc_id": "",
        },
    ]

    with corpus_path.open("w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper) + "\n")

    return corpus_path


@pytest.fixture
def sample_session_db(tmp_dir):
    """Create a temporary session database path."""
    return tmp_dir / "test_sessions.db"


# ─── Session-scoped corpus path ──────────────────────────────────────────────


@pytest.fixture(scope="session")
def session_corpus_path(tmp_path_factory):
    """Create a minimal test corpus once per session (session-scoped)."""
    import json

    tmp_dir = tmp_path_factory.mktemp("corpus")
    corpus_path = tmp_dir / "test_corpus.jsonl"
    papers = [
        {
            "doc_id": "PMID001",
            "title": "SGLT2 Inhibitors in Diabetic Kidney Disease",
            "abstract": "Sodium-glucose cotransporter 2 (SGLT2) inhibitors have shown significant renoprotective effects in patients with diabetic kidney disease. A randomized controlled trial demonstrated that dapagliflozin reduced the composite outcome of sustained decline in eGFR, end-stage kidney disease, or death from renal causes by 39% compared to placebo.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "001",
            "pmc_id": "",
        },
        {
            "doc_id": "PMID002",
            "title": "Chest Pain Differential Diagnosis in Emergency Settings",
            "abstract": "Acute chest pain is one of the most common presentations in the emergency department. The differential diagnosis includes acute coronary syndrome, aortic dissection, pulmonary embolism, tension pneumothorax, and pericarditis. Aortic dissection, while rare, carries a mortality rate of 1-2% per hour if untreated and requires immediate surgical consultation. Key distinguishing features include tearing chest pain radiating to the back and blood pressure differential between arms.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "002",
            "pmc_id": "",
        },
        {
            "doc_id": "PMID003",
            "title": "Pulmonary Embolism: Diagnosis and Management",
            "abstract": "Pulmonary embolism (PE) remains a significant cause of cardiovascular morbidity and mortality. D-dimer testing combined with clinical probability assessment using the Wells criteria provides an effective initial evaluation strategy. CT pulmonary angiography (CTPA) is the gold standard diagnostic test. Treatment includes anticoagulation with heparin followed by oral anticoagulants. Massive PE with hemodynamic instability may require systemic thrombolysis or surgical embolectomy.",
            "full_text": "",
            "source": "pubmed",
            "pmid": "003",
            "pmc_id": "",
        },
    ]

    with corpus_path.open("w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper) + "\n")

    return corpus_path


# ─── Session-scoped real-engine fixtures ─────────────────────────────────────


@pytest.fixture(scope="session")
def real_embedding_engine():
    """Shared real EmbeddingEngine instance (loaded once per session)."""
    from src.diagnostic_rag.retrieval.embedding_engine import EmbeddingEngine

    return EmbeddingEngine()


@pytest.fixture(scope="session")
def real_llm_engine():
    """Shared real LLMEngine instance (loaded once per session)."""
    from src.diagnostic_rag.inference.llm_engine import LLMEngine

    return LLMEngine()


@pytest.fixture(scope="session")
def real_knowledge_retriever(session_corpus_path, real_embedding_engine):
    """Shared real KnowledgeRetriever instance (loaded once per session)."""
    from src.diagnostic_rag.retrieval.knowledge_retriever import KnowledgeRetriever

    return KnowledgeRetriever(
        embedding_engine=real_embedding_engine, corpus_path=session_corpus_path
    )
