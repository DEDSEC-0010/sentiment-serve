"""
Response Schemas - Output models for API responses.

Provides consistent response structures with proper typing.
"""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class PredictionResponse(BaseModel):
    """Response for a single prediction."""

    text: str = Field(description="The analyzed text (preprocessed)")
    sentiment: str = Field(description="Predicted sentiment class")
    confidence: float = Field(ge=0, le=1, description="Confidence score (0-1)")
    probabilities: dict[str, float] = Field(
        description="Probability for each sentiment class"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "text": "I love this product!",
                "sentiment": "positive",
                "confidence": 0.92,
                "probabilities": {"positive": 0.92, "negative": 0.03, "neutral": 0.05},
            }
        }
    }


class BatchPredictionResponse(BaseModel):
    """Response for batch predictions."""

    predictions: list[PredictionResponse] = Field(
        description="List of prediction results"
    )
    count: int = Field(description="Number of predictions made")
    processing_time_ms: float = Field(
        description="Total processing time in milliseconds"
    )


class HealthResponse(BaseModel):
    """Response for health check endpoints."""

    status: str = Field(description="Health status")
    timestamp: str = Field(description="Current server timestamp")
    version: str = Field(description="API version")


class ReadinessResponse(BaseModel):
    """Response for readiness probe."""

    ready: bool = Field(description="Whether the service is ready to accept requests")
    model_loaded: bool = Field(description="Whether the ML model is loaded")
    model_version: Optional[str] = Field(
        default=None, description="Loaded model version"
    )
    checks: dict[str, bool] = Field(description="Individual readiness checks")


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str = Field(description="Error type")
    message: str = Field(description="Human-readable error message")
    detail: Optional[str] = Field(default=None, description="Additional error details")
    request_id: Optional[str] = Field(
        default=None, description="Request ID for debugging"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input",
                "detail": "Text cannot be empty",
                "request_id": "abc123",
            }
        }
    }


class ModelInfoResponse(BaseModel):
    """Response containing model information."""

    model_name: str
    model_version: str
    model_type: str
    classes: list[str]
    created_at: Optional[str] = None

    model_config = {
        "json_schema_extra": {
            "example": {
                "model_name": "sentiment_classifier",
                "model_version": "1.0.0",
                "model_type": "MultinomialNB",
                "classes": ["negative", "neutral", "positive"],
                "created_at": "2024-01-15T10:30:00Z",
            }
        }
    }


class DriftStatsResponse(BaseModel):
    """Response containing drift detection statistics."""

    window_size: int
    samples_in_window: int
    class_distribution: dict[str, float]
    mean_confidence: float
    baseline_distribution: Optional[dict[str, float]]
    drift_detected: bool
    drift_score: float
    last_updated: str
