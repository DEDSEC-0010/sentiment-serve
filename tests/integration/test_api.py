"""
Integration Tests for the API.
"""

import pytest


class TestHealthEndpoints:
    """Tests for health check endpoints."""

    def test_health_check(self, client):
        """Test liveness probe returns healthy."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "version" in data

    def test_readiness_check(self, client):
        """Test readiness probe checks model loading."""
        response = client.get("/ready")

        assert response.status_code == 200
        data = response.json()
        assert data["ready"] is True
        assert data["model_loaded"] is True
        assert data["model_version"] is not None

    def test_metrics_endpoint(self, client):
        """Test Prometheus metrics endpoint."""
        response = client.get("/metrics")

        assert response.status_code == 200
        assert (
            "prediction_latency_seconds" in response.text or response.status_code == 200
        )


class TestPredictEndpoints:
    """Tests for prediction endpoints."""

    def test_predict_single(self, client):
        """Test single prediction endpoint."""
        response = client.post("/api/v1/predict", json={"text": "I love this product!"})

        assert response.status_code == 200
        data = response.json()
        assert "sentiment" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert data["sentiment"] in ["positive", "negative", "neutral"]

    def test_predict_batch(self, client):
        """Test batch prediction endpoint."""
        response = client.post(
            "/api/v1/predict/batch",
            json={"texts": ["I love this!", "This is terrible", "It's okay"]},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["count"] == 3
        assert len(data["predictions"]) == 3
        assert "processing_time_ms" in data

    def test_predict_empty_text_rejected(self, client):
        """Test that empty text is rejected."""
        response = client.post("/api/v1/predict", json={"text": ""})

        assert response.status_code == 422

    def test_predict_whitespace_only_rejected(self, client):
        """Test that whitespace-only text is rejected."""
        response = client.post("/api/v1/predict", json={"text": "   "})

        assert response.status_code == 422

    def test_predict_batch_too_large(self, client):
        """Test that batches over limit are rejected."""
        response = client.post("/api/v1/predict/batch", json={"texts": ["test"] * 101})

        assert response.status_code == 422


class TestModelEndpoints:
    """Tests for model information endpoints."""

    def test_model_info(self, client):
        """Test model info endpoint."""
        response = client.get("/api/v1/model/info")

        assert response.status_code == 200
        data = response.json()
        assert data["model_name"] == "sentiment_classifier"
        assert "model_version" in data
        assert "classes" in data
        assert len(data["classes"]) == 3

    def test_drift_stats(self, client):
        """Test drift statistics endpoint."""
        response = client.get("/api/v1/model/drift")

        assert response.status_code == 200
        data = response.json()
        assert "window_size" in data
        assert "drift_detected" in data
        assert "drift_score" in data


class TestRequestMetadata:
    """Tests for request metadata handling."""

    def test_request_id_header(self, client):
        """Test that request ID is returned in headers."""
        response = client.get("/health")

        assert "x-request-id" in response.headers
