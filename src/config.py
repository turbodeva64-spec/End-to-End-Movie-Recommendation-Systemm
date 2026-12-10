"""Centralized configuration and path management for the application."""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_RAW_DIR: Path = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR: Path = BASE_DIR / "data" / "processed"
MODELS_DIR: Path = BASE_DIR / "models"

MAIN_DATA_PATH: Path = Path(os.getenv("MAIN_DATA_PATH", str(DATA_RAW_DIR / "main_data.csv")))
MOVIES_DATA_PATH: Path = Path(os.getenv("MOVIES_DATA_PATH", str(DATA_RAW_DIR / "movies.csv")))
REVIEWS_DATA_PATH: Path = Path(os.getenv("REVIEWS_DATA_PATH", str(DATA_RAW_DIR / "reviews.txt")))

SENTIMENT_MODEL_PATH: Path = Path(
    os.getenv("SENTIMENT_MODEL_PATH", str(MODELS_DIR / "sentiment_model.pkl"))
)
VECTORIZER_PATH: Path = Path(
    os.getenv("VECTORIZER_PATH", str(MODELS_DIR / "tfidf_vectorizer.pkl"))
)
MODEL_METRICS_PATH: Path = MODELS_DIR / "model_metrics.json"

TMDB_API_KEY: str = os.getenv("TMDB_API_KEY", "").strip()
TMDB_BASE_URL: str = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE_URL: str = "https://image.tmdb.org/t/p/original"

FLASK_HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT: int = int(os.getenv("PORT", "5000"))
FLASK_DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
REQUEST_TIMEOUT: float = float(os.getenv("REQUEST_TIMEOUT", "8.0"))
