"""Tests for the /v1/models endpoint."""

import pytest
from fastapi.testclient import TestClient
from app.server import app


class TestModels:
    """Test the model listing endpoint."""

    def test_list_models_endpoint(self):
        """GET /v1/models returns 200 with model list."""
        client = TestClient(app)
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert "data" in data
        assert len(data["data"]) >= 1
        # Verify model structure
        model = data["data"][0]
        assert "id" in model
        assert "object" in model

    def test_list_models_response_structure(self):
        """Response has expected shape."""
        client = TestClient(app)
        response = client.get("/v1/models")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data["data"], list)
        for m in data["data"]:
            assert m["object"] == "model"
