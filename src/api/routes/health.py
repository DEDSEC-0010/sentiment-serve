"""
Health Check Routes - Kubernetes-style probes.

Provides liveness and readiness endpoints for container orchestration.
"""

from datetime import datetime, timezone

from fastapi import APIRouter, Response
from loguru import logger

from src.api.dependencies import ModelLoaderDep, SettingsDep
from src.api.schemas.responses import HealthResponse, ReadinessResponse
from src.monitoring.metrics import get_metrics, get_metrics_content_type

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Check if the service is alive. Used by load balancers and orchestrators.",
)
async def health_check(settings: SettingsDep) -> HealthResponse:
    """
    Liveness probe - always returns 200 if the service is running.

    This endpoint should NOT check dependencies (database, model, etc.)
    It only confirms the service process is alive.
    """
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now(timezone.utc).isoformat(),
        version=settings.app_version,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    description="Check if the service is ready to accept traffic.",
)
async def readiness_check(
    loader: ModelLoaderDep, settings: SettingsDep
) -> ReadinessResponse:
    """
    Readiness probe - checks if all dependencies are ready.

    Returns 200 only if the model is loaded and the service
    can handle requests.
    """
    model_loaded = loader.is_loaded
    model_version = loader.get_version() if model_loaded else None

    checks = {
        "model_loaded": model_loaded,
    }

    all_ready = all(checks.values())

    if not all_ready:
        logger.warning("Readiness check failed", checks=checks)

    return ReadinessResponse(
        ready=all_ready,
        model_loaded=model_loaded,
        model_version=model_version,
        checks=checks,
    )


@router.get(
    "/metrics",
    summary="Prometheus metrics",
    description="Prometheus-compatible metrics endpoint.",
)
async def metrics() -> Response:
    """Expose Prometheus metrics."""
    return Response(content=get_metrics(), media_type=get_metrics_content_type())
