"""
FastAPI Application Factory.

Creates and configures the FastAPI application with:
- Middleware
- Exception handlers
- Route registration
- Startup/shutdown events
"""

import uuid
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any, AsyncGenerator, Callable

from fastapi import FastAPI, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from config.settings import get_settings
from src.api.routes import health, predict
from src.model.model_loader import ModelLoadError, get_model_loader
from src.monitoring.drift import get_drift_detector
from src.monitoring.logger import request_id_ctx, setup_logging
from src.monitoring.metrics import record_error, record_request, set_model_info


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup/shutdown events."""
    settings = get_settings()

    setup_logging()
    logger.info(
        "Starting application",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )

    try:
        loader = get_model_loader()
        loader.load(settings.model_dir)

        metadata = loader.metadata
        set_model_info(
            model_name=metadata.get("model_name", "unknown"),
            version=metadata.get("model_version", "unknown"),
            model_type=metadata.get("model_type", "unknown"),
        )

        if "classes" in metadata:
            expected_dist = {cls: 1.0 / len(metadata["classes"]) for cls in metadata["classes"]}
            get_drift_detector().set_baseline(expected_dist)

    except ModelLoadError as e:
        logger.error("Failed to load model on startup", error=str(e))

    logger.info("Application startup complete")

    yield

    logger.info("Shutting down application")
    get_model_loader().unload()


def create_app() -> FastAPI:
    """Factory function to create the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Production ML model serving API for sentiment analysis",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_middleware(request: Request, call_next: Callable[[Request], Any]) -> Response:
        """Add request ID, logging, and metrics to each request."""
        request_id = str(uuid.uuid4())[:8]
        request_id_ctx.set(request_id)

        start_time = perf_counter()

        try:
            response = await call_next(request)
            duration = perf_counter() - start_time

            record_request(
                method=request.method,
                endpoint=request.url.path,
                status=response.status_code,
                duration=duration,
            )

            response.headers["X-Request-ID"] = request_id

            return response

        except Exception as e:
            duration = perf_counter() - start_time
            logger.exception(
                "Request failed",
                request_id=request_id,
                path=request.url.path,
                error=str(e),
            )
            record_error(type(e).__name__, request.url.path)
            raise

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        """Handle uncaught exceptions."""
        request_id = request_id_ctx.get()
        logger.exception(
            "Unhandled exception",
            request_id=request_id,
            path=request.url.path,
            error=str(exc),
        )

        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred",
                "request_id": request_id,
            },
        )

    app.include_router(health.router)
    app.include_router(predict.router, prefix=settings.api_prefix)
    app.include_router(predict.model_router, prefix=settings.api_prefix)

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        """Root endpoint redirect to docs."""
        return {
            "message": f"Welcome to {settings.app_name}",
            "docs": "/docs",
            "health": "/health",
        }

    return app


app = create_app()
