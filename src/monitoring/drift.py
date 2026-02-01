"""
Basic Model Drift Detection.

Monitors prediction distribution to detect potential model drift.
In production, you'd use more sophisticated statistical tests.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from loguru import logger


@dataclass
class DriftStats:
    """Current drift detection statistics."""

    window_size: int
    samples_in_window: int
    class_distribution: dict[str, float]
    mean_confidence: float
    baseline_distribution: Optional[dict[str, float]]
    drift_detected: bool
    drift_score: float
    last_updated: str


class DriftDetector:
    """Monitors prediction distributions for potential model drift."""

    def __init__(self, window_size: int = 1000, drift_threshold: float = 0.15):
        self.window_size = window_size
        self.drift_threshold = drift_threshold

        self._predictions: deque[str] = deque(maxlen=window_size)
        self._confidences: deque[float] = deque(maxlen=window_size)
        self._baseline_distribution: Optional[dict[str, float]] = None

    def record_prediction(self, sentiment: str, confidence: float) -> None:
        """Record a prediction for drift monitoring."""
        self._predictions.append(sentiment)
        self._confidences.append(confidence)

    def set_baseline(self, distribution: dict[str, float]) -> None:
        """Set the baseline distribution to compare against."""
        self._baseline_distribution = distribution
        logger.info("Drift baseline set", distribution=distribution)

    def _calculate_distribution(self) -> dict[str, float]:
        """Calculate current class distribution."""
        if not self._predictions:
            return {}

        counts: dict[str, int] = {}
        for pred in self._predictions:
            counts[pred] = counts.get(pred, 0) + 1

        total = len(self._predictions)
        return {k: v / total for k, v in counts.items()}

    def _calculate_drift_score(
        self, current: dict[str, float], baseline: dict[str, float]
    ) -> float:
        """Calculate drift score using simple distribution difference."""
        all_classes = set(current.keys()) | set(baseline.keys())

        total_diff = 0.0
        for cls in all_classes:
            curr_val = current.get(cls, 0.0)
            base_val = baseline.get(cls, 0.0)
            total_diff += abs(curr_val - base_val)

        return total_diff / 2

    def get_stats(self) -> DriftStats:
        """Get current drift detection statistics."""
        current_dist = self._calculate_distribution()
        mean_conf = (
            float(np.mean(list(self._confidences))) if self._confidences else 0.0
        )

        drift_score = 0.0
        drift_detected = False

        if self._baseline_distribution and current_dist:
            drift_score = self._calculate_drift_score(
                current_dist, self._baseline_distribution
            )
            drift_detected = drift_score > self.drift_threshold

            if drift_detected:
                logger.warning(
                    "Potential model drift detected",
                    drift_score=drift_score,
                    threshold=self.drift_threshold,
                    current_distribution=current_dist,
                    baseline_distribution=self._baseline_distribution,
                )

        return DriftStats(
            window_size=self.window_size,
            samples_in_window=len(self._predictions),
            class_distribution=current_dist,
            mean_confidence=mean_conf,
            baseline_distribution=self._baseline_distribution,
            drift_detected=drift_detected,
            drift_score=drift_score,
            last_updated=datetime.now(timezone.utc).isoformat(),
        )

    def reset(self) -> None:
        """Reset drift detector state."""
        self._predictions.clear()
        self._confidences.clear()
        logger.info("Drift detector reset")


_detector: Optional[DriftDetector] = None


def get_drift_detector() -> DriftDetector:
    """Get the global drift detector instance."""
    global _detector
    if _detector is None:
        _detector = DriftDetector()
    return _detector
