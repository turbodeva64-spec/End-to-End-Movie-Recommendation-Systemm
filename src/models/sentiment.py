"""Sentiment inference service for movie reviews."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from src.config import SENTIMENT_MODEL_PATH, VECTORIZER_PATH


class SentimentAnalyzer:
    """Loads the trained TF-IDF vectorizer and classifier to score review sentiment."""

    def __init__(
        self,
        model_path: Path = SENTIMENT_MODEL_PATH,
        vectorizer_path: Path = VECTORIZER_PATH,
    ) -> None:
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        if not self.model_path.exists() or not self.vectorizer_path.exists():
            raise FileNotFoundError(
                f"Sentiment model artifacts not found at {self.model_path} and {self.vectorizer_path}. "
                "Run `python -m src.models.train_sentiment` first."
            )
        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(self.vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)

    def predict(self, review_text: str) -> str:
        """Predict whether a review string expresses ``Good`` (1) or ``Bad`` (0) sentiment."""
        cleaned = (review_text or "").strip()
        if not cleaned:
            return "Bad"
        features = self.vectorizer.transform([cleaned])
        pred = int(self.model.predict(features)[0])
        return "Good" if pred == 1 else "Bad"

    def predict_with_confidence(self, review_text: str) -> dict[str, Any]:
        """Predict label and optional probability confidence for a review string."""
        cleaned = (review_text or "").strip()
        if not cleaned:
            return {"label": "Bad", "prediction": 0, "confidence": None}
        features = self.vectorizer.transform([cleaned])
        pred = int(self.model.predict(features)[0])
        confidence: float | None = None
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(features)[0]
            confidence = round(float(max(probs)), 4)
        return {
            "label": "Good" if pred == 1 else "Bad",
            "prediction": pred,
            "confidence": confidence,
        }

    def predict_reviews(self, reviews: list[str]) -> dict[str, str]:
        """Score a list of review strings, preserving insertion order."""
        scored: dict[str, str] = {}
        for text in reviews:
            cleaned = (text or "").strip()
            if cleaned:
                scored[cleaned] = self.predict(cleaned)
        return scored
