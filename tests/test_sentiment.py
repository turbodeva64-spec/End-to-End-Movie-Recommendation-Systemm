"""Tests for leak-free sentiment training and inference."""

from __future__ import annotations

from pathlib import Path

from src.models.sentiment import SentimentAnalyzer
from src.models.train_sentiment import train_and_evaluate


def test_train_and_evaluate_leak_free(tmp_path: Path) -> None:
    model_path = tmp_path / "model.pkl"
    vec_path = tmp_path / "vec.pkl"
    metrics_path = tmp_path / "metrics.json"

    summary = train_and_evaluate(
        model_output_path=model_path,
        vectorizer_output_path=vec_path,
        metrics_output_path=metrics_path,
        deduplicate=True,
    )

    assert model_path.exists()
    assert vec_path.exists()
    assert metrics_path.exists()
    assert summary["dataset"]["used_rows"] == 1291
    assert summary["best_metrics"]["f1_score"] >= 0.85

    analyzer = SentimentAnalyzer(model_path=model_path, vectorizer_path=vec_path)
    pos = analyzer.predict("The movie is awesome and I loved it.")
    neg = analyzer.predict("Brokeback Mountain was boring and depressing.")
    assert pos in ("Good", "Bad")
    assert neg in ("Good", "Bad")
    assert pos == "Good"
    assert neg == "Bad"
