"""
Prometheus Metrics for ML Model Serving.

Exposes key metrics for monitoring:
- Request latency (histogram)
- Prediction counts by class
- Error rates
- Model info
"""

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    Info,
    generate_latest,
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Time spent processing prediction requests",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5],
)

PREDICTION_COUNT = Counter(
    "predictions_total", "Total number of predictions made", ["sentiment", "source"]
)

PREDICTION_CONFIDENCE = Histogram(
    "prediction_confidence",
    "Distribution of prediction confidence scores",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
)

REQUEST_COUNT = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds", "HTTP request latency", ["method", "endpoint"]
)

ERROR_COUNT = Counter("errors_total", "Total errors by type", ["error_type", "endpoint"])

MODEL_INFO = Info("model", "Information about the loaded model")

BATCH_SIZE = Histogram(
    "batch_size",
    "Distribution of batch sizes for batch predictions",
    buckets=[1, 5, 10, 25, 50, 100, 250, 500],
)


def record_prediction(sentiment: str, confidence: float, source: str = "api") -> None:
    """Record a prediction event."""
    PREDICTION_COUNT.labels(sentiment=sentiment, source=source).inc()
    PREDICTION_CONFIDENCE.observe(confidence)


def record_prediction_latency(duration: float) -> None:
    """Record prediction latency in seconds."""
    PREDICTION_LATENCY.observe(duration)


def record_request(method: str, endpoint: str, status: int, duration: float) -> None:
    """Record an HTTP request."""
    REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=str(status)).inc()
    REQUEST_LATENCY.labels(method=method, endpoint=endpoint).observe(duration)


def record_error(error_type: str, endpoint: str) -> None:
    """Record an error."""
    ERROR_COUNT.labels(error_type=error_type, endpoint=endpoint).inc()


def set_model_info(model_name: str, version: str, model_type: str) -> None:
    """Set model information label."""
    MODEL_INFO.info({"name": model_name, "version": version, "type": model_type})


def record_batch_size(size: int) -> None:
    """Record batch prediction size."""
    BATCH_SIZE.observe(size)


def get_metrics() -> bytes:
    """Generate Prometheus metrics output."""
    return generate_latest()


def get_metrics_content_type() -> str:
    """Get the content type for Prometheus metrics."""
    return CONTENT_TYPE_LATEST
