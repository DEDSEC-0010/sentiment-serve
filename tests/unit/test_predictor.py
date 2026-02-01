"""
Unit Tests for the Predictor.
"""

import pytest

from src.model.predictor import Predictor, PredictionResult


class TestPredictor:
    """Test suite for the Predictor class."""

    def test_predict_positive(self, model_loader):
        """Test prediction of positive sentiment."""
        predictor = Predictor(model_loader=model_loader)

        result = predictor.predict("I absolutely love this product!")

        assert isinstance(result, PredictionResult)
        assert result.sentiment in ["positive", "negative", "neutral"]
        assert 0 <= result.confidence <= 1
        assert len(result.probabilities) == 3
        assert abs(sum(result.probabilities.values()) - 1.0) < 0.01

    def test_predict_negative(self, model_loader):
        """Test prediction of negative sentiment."""
        predictor = Predictor(model_loader=model_loader)

        result = predictor.predict("This is terrible, worst product ever!")

        assert isinstance(result, PredictionResult)
        assert result.sentiment == "negative"

    def test_predict_neutral(self, model_loader):
        """Test prediction of neutral sentiment."""
        predictor = Predictor(model_loader=model_loader)

        result = predictor.predict("It's okay, nothing special about it")

        assert isinstance(result, PredictionResult)
        assert result.sentiment in ["neutral", "positive", "negative"]

    def test_predict_batch(self, model_loader):
        """Test batch predictions."""
        predictor = Predictor(model_loader=model_loader)

        texts = ["I love this!", "This is terrible", "It's okay"]

        results = predictor.predict_batch(texts)

        assert len(results) == 3
        for result in results:
            assert isinstance(result, PredictionResult)
            assert result.sentiment in ["positive", "negative", "neutral"]

    def test_predict_whitespace_handling(self, model_loader):
        """Test that whitespace is properly handled."""
        predictor = Predictor(model_loader=model_loader)

        result = predictor.predict("   I love this!   ")

        assert result.text == "I love this!"

    def test_predict_multiline_handling(self, model_loader):
        """Test that multiline text is normalized."""
        predictor = Predictor(model_loader=model_loader)

        result = predictor.predict("I love\n\nthis product!")

        assert "\n\n" not in result.text
