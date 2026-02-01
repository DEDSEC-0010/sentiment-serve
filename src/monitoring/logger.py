"""
Structured Logging Configuration.

Sets up loguru for production-ready JSON logging with:
- Structured log format
- Request ID tracking
- Performance timing
"""

import sys
from contextvars import ContextVar
from functools import wraps
from time import perf_counter
from typing import Any, Callable

from loguru import logger

from config.settings import get_settings

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="no-request")


def setup_logging() -> None:
    """Configure logging based on settings."""
    settings = get_settings()

    logger.remove()

    if settings.log_format == "json":
        logger.add(
            sys.stdout, level=settings.log_level, format="{message}", serialize=True
        )
    else:
        logger.add(
            sys.stdout,
            level=settings.log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "{message}",
            colorize=True,
        )

    logger.info(
        "Logging configured",
        level=settings.log_level,
        format=settings.log_format,
        environment=settings.environment,
    )


def get_logger():
    """Get the configured logger instance."""
    return logger


def log_execution_time(func: Callable) -> Callable:
    """Decorator to log function execution time."""

    @wraps(func)
    async def async_wrapper(*args, **kwargs) -> Any:
        start = perf_counter()
        try:
            result = await func(*args, **kwargs)
            duration = perf_counter() - start
            logger.debug(
                f"{func.__name__} completed", duration_ms=round(duration * 1000, 2)
            )
            return result
        except Exception as e:
            duration = perf_counter() - start
            logger.error(
                f"{func.__name__} failed",
                duration_ms=round(duration * 1000, 2),
                error=str(e),
            )
            raise

    @wraps(func)
    def sync_wrapper(*args, **kwargs) -> Any:
        start = perf_counter()
        try:
            result = func(*args, **kwargs)
            duration = perf_counter() - start
            logger.debug(
                f"{func.__name__} completed", duration_ms=round(duration * 1000, 2)
            )
            return result
        except Exception as e:
            duration = perf_counter() - start
            logger.error(
                f"{func.__name__} failed",
                duration_ms=round(duration * 1000, 2),
                error=str(e),
            )
            raise

    import asyncio

    if asyncio.iscoroutinefunction(func):
        return async_wrapper
    return sync_wrapper
