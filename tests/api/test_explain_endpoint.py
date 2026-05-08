"""Tests for the /explain endpoint schema repair (Task 3.7).

Validates:
- /explain returns only {query_id, status, timeline, explainability, hypotheses}
- provenance key is NOT present in the response
- HTTP 404 returned for unknown query_id
- trace hypotheses/explainability are populated when set via the repository

These tests exercise the post-refactor architecture:
the ``TraceRepository`` is the authoritative state store, accessed via the
module-level FastAPI container (`_container.trace_repository`).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.diagnostic_rag.api.server import _container, app


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_trace_store():
    """Clear the container's TraceRepository before/after each test."""
    _container.trace_repository._store.clear()
    yield
    _container.trace_repository._store.clear()


@pytest.fixture
def repo():
    """Direct handle to the container's TraceRepository."""
    return _container.trace_repository


class TestExplainEndpointSchema:
    """Test that /explain returns the correct response shape."""

    def test_explain_returns_correct_keys(self, client, repo):
        """The /explain response should contain exactly the 5 expected keys."""
        repo.create("test-query-1", "seed query", None)
        repo.record_event("test-query-1", "router", "test", 1.0)
        repo.set_status("test-query-1", "complete")
        repo.set_explainability("test-query-1", {"shapley": {"chunks": []}})
        repo.set_hypotheses("test-query-1", {"suspected": {"diagnosis": "Migraine"}})

        response = client.post("/explain", json={"query_id": "test-query-1"})
        assert response.status_code == 200
        data = response.json()

        expected_keys = {"query_id", "status", "timeline", "explainability", "hypotheses"}
        assert set(data.keys()) == expected_keys

    def test_explain_does_not_return_provenance(self, client, repo):
        """The /explain response must NOT contain a 'provenance' key."""
        repo.create("test-query-2", "seed query", None)
        repo.set_status("test-query-2", "complete")
        repo.set_explainability("test-query-2", {})
        repo.set_hypotheses("test-query-2", {})

        response = client.post("/explain", json={"query_id": "test-query-2"})
        assert response.status_code == 200
        data = response.json()

        assert "provenance" not in data

    def test_explain_returns_404_for_unknown_query_id(self, client):
        """Unknown query_id should return HTTP 404."""
        response = client.post("/explain", json={"query_id": "nonexistent-id"})
        assert response.status_code == 404
        data = response.json()
        assert "query_id not found" in data["detail"]

    def test_explain_returns_defaults_for_missing_trace_keys(self, client, repo):
        """When trace lacks explainability/hypotheses, defaults to empty dicts."""
        repo.create("test-query-3", "seed query", None)
        # status stays "running"; explainability/hypotheses default to {}

        response = client.post("/explain", json={"query_id": "test-query-3"})
        assert response.status_code == 200
        data = response.json()

        assert data["query_id"] == "test-query-3"
        assert data["status"] == "running"
        assert data["timeline"] == []
        assert data["explainability"] == {}
        assert data["hypotheses"] == {}

    def test_explain_returns_running_status_by_default(self, client, repo):
        """A freshly-created trace has status 'running' until set_status is called."""
        repo.create("test-query-4", "seed query", None)

        response = client.post("/explain", json={"query_id": "test-query-4"})
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
