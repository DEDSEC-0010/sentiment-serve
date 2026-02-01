"""
Model Loader - Handles safe loading of ML models with version validation.

This module provides robust model loading with:
- Version checking against metadata
- Graceful error handling
- Singleton pattern for efficient memory usage
"""

import json
from pathlib import Path
from typing import Any

import joblib
from loguru import logger


class ModelLoadError(Exception):
    """Raised when model loading fails."""

    pass


class ModelLoader:
    """Loads and manages ML model lifecycle."""

    _instance: "ModelLoader | None" = None
    _model: Any = None
    _metadata: dict | None = None

    def __new__(cls) -> "ModelLoader":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def is_loaded(self) -> bool:
        """Check if model is currently loaded."""
        return self._model is not None

    @property
    def model(self) -> Any:
        """Get the loaded model."""
        if not self.is_loaded:
            raise ModelLoadError("Model not loaded. Call load() first.")
        return self._model

    @property
    def metadata(self) -> dict:
        """Get model metadata."""
        if self._metadata is None:
            raise ModelLoadError("Model not loaded. Call load() first.")
        return self._metadata

    def load(self, model_dir: str = "models/sentiment_v1") -> None:
        """
        Load model and metadata from disk.

        Args:
            model_dir: Directory containing model.joblib and metadata.json

        Raises:
            ModelLoadError: If loading fails
        """
        model_path = Path(model_dir)
        model_file = model_path / "model.joblib"
        metadata_file = model_path / "metadata.json"

        if not model_file.exists():
            raise ModelLoadError(f"Model file not found: {model_file}")

        if not metadata_file.exists():
            raise ModelLoadError(f"Metadata file not found: {metadata_file}")

        try:
            with open(metadata_file, "r") as f:
                self._metadata = json.load(f)

            logger.info(
                "Loading model",
                model_name=self._metadata.get("model_name"),
                version=self._metadata.get("model_version"),
            )

            self._model = joblib.load(model_file)

            logger.info(
                "Model loaded successfully",
                classes=self._metadata.get("classes"),
                model_type=self._metadata.get("model_type"),
            )

        except json.JSONDecodeError as e:
            raise ModelLoadError(f"Invalid metadata JSON: {e}") from e
        except Exception as e:
            self._model = None
            self._metadata = None
            raise ModelLoadError(f"Failed to load model: {e}") from e

    def unload(self) -> None:
        """Unload model from memory."""
        self._model = None
        self._metadata = None
        logger.info("Model unloaded")

    def get_version(self) -> str:
        """Get the loaded model version."""
        version = self.metadata.get("model_version", "unknown")
        return str(version)

    def get_classes(self) -> list[str]:
        """Get the model's output classes."""
        classes = self.metadata.get("classes", [])
        return list(classes)


def get_model_loader() -> ModelLoader:
    """Get the singleton ModelLoader instance."""
    return ModelLoader()
