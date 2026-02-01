"""
Application Settings - Centralized configuration management.

Uses Pydantic Settings for type-safe configuration with environment variable support.
Following 12-factor app principles for production deployments.
"""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Application
    app_name: str = "SentimentServe"
    app_version: str = "1.0.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # Model
    model_dir: str = "models/sentiment_v1"

    # Logging
    log_level: str = "INFO"
    log_format: Literal["json", "pretty"] = "json"

    # API
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = ["*"]

    # Rate Limiting (for production)
    rate_limit_requests: int = 100
    rate_limit_window: int = 60

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_development(self) -> bool:
        return self.environment == "development"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
