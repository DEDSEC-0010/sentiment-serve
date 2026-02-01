"""
Prediction Routes - Core inference endpoints.

Provides single and batch prediction endpoints with metrics tracking.
"""

from time import perf_counter

from fastapi import APIRouter, HTTPException, status
from loguru import logger

from src.api.dependencies import DriftDetectorDep, ModelLoaderDep, PredictorDep
from src.api.schemas.requests import BatchPredictRequest, PredictRequest
from src.api.schemas.responses import (
    BatchPredictionResponse,
    DriftStatsResponse,
    ErrorResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from src.model.model_loader import ModelLoadError
from src.monitoring.metrics import (
    record_batch_size,
    record_prediction,
    record_prediction_latency,
)

router = APIRouter(prefix="/predict", tags=["Predictions"])


@router.post(
    "",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    },
    summary="Analyze sentiment",
    description="Analyze the sentiment of a single text input.",
)
async def predict(
    request: PredictRequest, predictor: PredictorDep, drift_detector: DriftDetectorDep
) -> PredictionResponse:
    """Make a single sentiment prediction."""
    start_time = perf_counter()

    try:
        result = predictor.predict(request.text)

        duration = perf_counter() - start_time
        record_prediction_latency(duration)
        record_prediction(result.sentiment, result.confidence)
        drift_detector.record_prediction(result.sentiment, result.confidence)

        logger.info(
            "Prediction completed",
            sentiment=result.sentiment,
            confidence=round(result.confidence, 3),
            duration_ms=round(duration * 1000, 2),
        )

        return PredictionResponse(
            text=result.text,
            sentiment=result.sentiment,
            confidence=result.confidence,
            probabilities=result.probabilities,
        )

    except ModelLoadError as e:
        logger.error("Model not loaded", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please try again later.",
        ) from e
    except Exception as e:
        logger.exception("Prediction failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during prediction",
        ) from e


@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid input"},
        503: {"model": ErrorResponse, "description": "Model not loaded"},
    },
    summary="Batch analyze sentiment",
    description="Analyze the sentiment of multiple texts in a single request.",
)
async def predict_batch(
    request: BatchPredictRequest,
    predictor: PredictorDep,
    drift_detector: DriftDetectorDep,
) -> BatchPredictionResponse:
    """Make batch sentiment predictions."""
    start_time = perf_counter()

    try:
        results = predictor.predict_batch(request.texts)

        duration = perf_counter() - start_time
        record_batch_size(len(results))

        for result in results:
            record_prediction(result.sentiment, result.confidence)
            drift_detector.record_prediction(result.sentiment, result.confidence)

        logger.info(
            "Batch prediction completed",
            count=len(results),
            duration_ms=round(duration * 1000, 2),
        )

        predictions = [
            PredictionResponse(
                text=r.text,
                sentiment=r.sentiment,
                confidence=r.confidence,
                probabilities=r.probabilities,
            )
            for r in results
        ]

        return BatchPredictionResponse(
            predictions=predictions,
            count=len(predictions),
            processing_time_ms=round(duration * 1000, 2),
        )

    except ModelLoadError as e:
        logger.error("Model not loaded", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please try again later.",
        ) from e
    except Exception as e:
        logger.exception("Batch prediction failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during batch prediction",
        ) from e


model_router = APIRouter(prefix="/model", tags=["Model"])


@model_router.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Get model information",
    description="Get information about the currently loaded model.",
)
async def get_model_info(loader: ModelLoaderDep) -> ModelInfoResponse:
    """Get information about the loaded model."""
    if not loader.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Model not loaded"
        )

    metadata = loader.metadata
    return ModelInfoResponse(
        model_name=metadata.get("model_name", "unknown"),
        model_version=metadata.get("model_version", "unknown"),
        model_type=metadata.get("model_type", "unknown"),
        classes=metadata.get("classes", []),
        created_at=metadata.get("created_at"),
    )


@model_router.get(
    "/drift",
    response_model=DriftStatsResponse,
    summary="Get drift statistics",
    description="Get current model drift detection statistics.",
)
async def get_drift_stats(drift_detector: DriftDetectorDep) -> DriftStatsResponse:
    """Get drift detection statistics."""
    stats = drift_detector.get_stats()
    return DriftStatsResponse(
        window_size=stats.window_size,
        samples_in_window=stats.samples_in_window,
        class_distribution=stats.class_distribution,
        mean_confidence=stats.mean_confidence,
        baseline_distribution=stats.baseline_distribution,
        drift_detected=stats.drift_detected,
        drift_score=stats.drift_score,
        last_updated=stats.last_updated,
    )
