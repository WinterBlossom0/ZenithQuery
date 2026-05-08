"""Tests for the strict-mode global exception handler."""

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import src.diagnostic_rag.api.server as server


class TestStrictModeHandler:
    """Verify the global exception handler returns structured JSON for unhandled exceptions."""

    @pytest.fixture(autouse=True)
    def setup(self):
        """Add temporary routes that raise exceptions for testing."""
        @server.app.get("/test-unhandled")
        def _raise_unhandled():
            raise RuntimeError("something broke")

        @server.app.get("/test-http-exception")
        def _raise_http():
            raise HTTPException(status_code=403, detail="forbidden")

        @server.app.get("/test-http-exception-dict")
        def _raise_http_dict():
            raise HTTPException(
                status_code=500,
                detail={"component": "test", "error_class": "Err", "message": "x"},
            )

        yield

        # Clean up test routes
        server.app.routes[:] = [
            r for r in server.app.routes
            if getattr(r, "path", None) not in (
                "/test-unhandled", "/test-http-exception", "/test-http-exception-dict"
            )
        ]

    def test_unhandled_exception_returns_500_with_structured_detail(self):
        client = TestClient(server.app, raise_server_exceptions=False)
        response = client.get("/test-unhandled")
        assert response.status_code == 500
        body = response.json()
        detail = body["detail"]
        assert detail["component"] == "diagnostic_rag_api"
        assert detail["error_class"] == "RuntimeError"
        assert detail["message"] == "something broke"
        assert detail["path"] == "/test-unhandled"

    def test_http_exception_passes_through_with_string_detail(self):
        client = TestClient(server.app, raise_server_exceptions=False)
        response = client.get("/test-http-exception")
        assert response.status_code == 403
        body = response.json()
        assert body["detail"] == "forbidden"

    def test_http_exception_passes_through_with_dict_detail(self):
        client = TestClient(server.app, raise_server_exceptions=False)
        response = client.get("/test-http-exception-dict")
        assert response.status_code == 500
        body = response.json()
        assert body["detail"] == {"component": "test", "error_class": "Err", "message": "x"}
