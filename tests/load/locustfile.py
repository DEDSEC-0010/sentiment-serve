"""
Load Testing with Locust.

Run with:
    locust -f tests/load/locustfile.py --host=http://localhost:8000
"""

from locust import HttpUser, task, between


class SentimentAPIUser(HttpUser):
    """Simulates user behavior for load testing."""

    wait_time = between(0.5, 2.0)

    @task(10)
    def predict_single(self):
        """Single prediction - most common operation."""
        self.client.post(
            "/api/v1/predict", json={"text": "I love this product, it's amazing!"}
        )

    @task(3)
    def predict_batch_small(self):
        """Small batch prediction."""
        self.client.post(
            "/api/v1/predict/batch",
            json={
                "texts": [
                    "Great product!",
                    "Terrible experience",
                    "It's okay",
                    "Love it!",
                    "Would not recommend",
                ]
            },
        )

    @task(1)
    def predict_batch_medium(self):
        """Medium batch prediction."""
        texts = ["This is test text number {}".format(i) for i in range(20)]
        self.client.post("/api/v1/predict/batch", json={"texts": texts})

    @task(5)
    def health_check(self):
        """Health check - called frequently by load balancers."""
        self.client.get("/health")

    @task(2)
    def readiness_check(self):
        """Readiness check."""
        self.client.get("/ready")

    @task(1)
    def get_model_info(self):
        """Model info request."""
        self.client.get("/api/v1/model/info")

    @task(1)
    def get_drift_stats(self):
        """Drift statistics request."""
        self.client.get("/api/v1/model/drift")
