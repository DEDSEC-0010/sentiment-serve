"""
Dependency Injection for FastAPI.

Provides model and predictor instances to route handlers.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from src.model.model_loader import ModelLoader, get_model_loader
from src.model.predictor import Predictor, get_predictor
from src.monitoring.drift import DriftDetector, get_drift_detector
from config.settings import Settings, get_settings


def get_model_loader_dep() -> ModelLoader:
    """Dependency that provides the ModelLoader singleton."""
    return get_model_loader()


def get_predictor_dep(
    loader: Annotated[ModelLoader, Depends(get_model_loader_dep)],
) -> Predictor:
    """Dependency that provides a Predictor instance."""
    return Predictor(model_loader=loader)


def get_drift_detector_dep() -> DriftDetector:
    """Dependency that provides the DriftDetector singleton."""
    return get_drift_detector()


def get_settings_dep() -> Settings:
    """Dependency that provides application settings."""
    return get_settings()


ModelLoaderDep = Annotated[ModelLoader, Depends(get_model_loader_dep)]
PredictorDep = Annotated[Predictor, Depends(get_predictor_dep)]
DriftDetectorDep = Annotated[DriftDetector, Depends(get_drift_detector_dep)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
