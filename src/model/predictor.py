"""
Predictor - High-level inference interface for the sentiment model.

Provides a clean API for making predictions with:
- Input preprocessing
- Confidence scores
- Batch prediction support
"""

from dataclasses import dataclass

from src.model.model_loader import ModelLoader, get_model_loader


@dataclass
class PredictionResult:
    """Result of a single prediction."""

    text: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]


class Predictor:
    """Interface for model predictions."""

    def __init__(self, model_loader: ModelLoader | None = None):
        self._loader = model_loader or get_model_loader()

    def _preprocess(self, text: str) -> str:
        """Preprocess input text."""
        text = text.strip()
        text = " ".join(text.split())
        return text

    def predict(self, text: str) -> PredictionResult:
        """
        Make a single prediction.

        Args:
            text: Input text to classify

        Returns:
            PredictionResult with sentiment, confidence, and probabilities
        """
        processed_text = self._preprocess(text)

        model = self._loader.model
        classes = self._loader.get_classes()

        prediction = model.predict([processed_text])[0]
        proba = model.predict_proba([processed_text])[0]

        probabilities = {cls: float(prob) for cls, prob in zip(classes, proba, strict=False)}
        confidence = float(max(proba))

        return PredictionResult(
            text=processed_text,
            sentiment=prediction,
            confidence=confidence,
            probabilities=probabilities,
        )

    def predict_batch(self, texts: list[str]) -> list[PredictionResult]:
        """
        Make batch predictions for efficiency.

        Args:
            texts: List of input texts

        Returns:
            List of PredictionResults
        """
        processed_texts = [self._preprocess(t) for t in texts]

        model = self._loader.model
        classes = self._loader.get_classes()

        predictions = model.predict(processed_texts)
        probas = model.predict_proba(processed_texts)

        results = []
        for text, pred, proba in zip(processed_texts, predictions, probas, strict=False):
            probabilities = {cls: float(prob) for cls, prob in zip(classes, proba, strict=False)}
            results.append(
                PredictionResult(
                    text=text,
                    sentiment=pred,
                    confidence=float(max(proba)),
                    probabilities=probabilities,
                )
            )

        return results


def get_predictor() -> Predictor:
    """Get a Predictor instance."""
    return Predictor()
