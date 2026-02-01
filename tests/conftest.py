"""
Pytest Configuration and Fixtures.
"""

import pytest
from fastapi.testclient import TestClient

from config.settings import Settings
from src.model.model_loader import ModelLoader


@pytest.fixture(scope="session")
def test_settings():
    """Override settings for testing."""
    return Settings(
        environment="development",
        model_dir="models/sentiment_v1",
        log_level="DEBUG",
        log_format="pretty",
    )


@pytest.fixture(scope="session")
def trained_model(test_settings):
    """Ensure model is trained and available for tests."""
    import subprocess
    import sys
    from pathlib import Path

    model_path = Path(test_settings.model_dir) / "model.joblib"
    if not model_path.exists():
        subprocess.run([sys.executable, "train_model.py"], check=True)

    return model_path


@pytest.fixture
def model_loader(trained_model, test_settings):
    """Provide a loaded ModelLoader for tests."""
    loader = ModelLoader()
    loader.load(test_settings.model_dir)
    yield loader
    loader.unload()


@pytest.fixture
def client(trained_model, monkeypatch):
    """Test client for the FastAPI application."""
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("LOG_FORMAT", "pretty")

    from src.api.main import create_app

    app = create_app()

    with TestClient(app) as test_client:
        yield test_client
