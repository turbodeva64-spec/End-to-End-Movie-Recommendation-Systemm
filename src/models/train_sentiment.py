"""Reproducible, leak-free sentiment model training pipeline."""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.config import (
    MODEL_METRICS_PATH,
    MODELS_DIR,
    REVIEWS_DATA_PATH,
    SENTIMENT_MODEL_PATH,
    VECTORIZER_PATH,
)
from src.data.loader import load_reviews_dataset


def _get_stopwords() -> list[str]:
    """Load English stopwords from NLTK if cached locally, else fall back to scikit-learn."""
    try:
        from nltk.corpus import stopwords

        return list(stopwords.words("english"))
    except LookupError:
        return sorted(ENGLISH_STOP_WORDS)


def train_and_evaluate(
    reviews_path: Path = REVIEWS_DATA_PATH,
    model_output_path: Path = SENTIMENT_MODEL_PATH,
    vectorizer_output_path: Path = VECTORIZER_PATH,
    metrics_output_path: Path = MODEL_METRICS_PATH,
    deduplicate: bool = True,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train and benchmark the four sentiment classifiers without train-test data leakage.

    Fixes two critical defects in ``Sentimental Analysis on Reviews.ipynb``:
    1. Deduplicates ``reviews.txt`` prior to splitting (5,627 of 6,918 rows are exact duplicates).
    2. Fits ``TfidfVectorizer`` exclusively on ``X_train`` rather than the entire dataset.
    """
    raw_df = load_reviews_dataset(reviews_path, deduplicate=False)
    df = load_reviews_dataset(reviews_path, deduplicate=deduplicate)

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["Comments"],
        df["Reviews"],
        test_size=test_size,
        random_state=random_state,
        stratify=df["Reviews"],
    )

    stopset = _get_stopwords()
    vectorizer = TfidfVectorizer(
        use_idf=True,
        lowercase=True,
        strip_accents="ascii",
        stop_words=stopset,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    candidates = {
        "RandomForestClassifier": RandomForestClassifier(random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=random_state),
        "SVC": SVC(kernel="linear", random_state=random_state),
        "MultinomialNB": MultinomialNB(),
    }

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred).tolist()
        results.append(
            {
                "model_name": name,
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "confusion_matrix": cm,
            }
        )
        trained_models[name] = clf

    best_entry = max(results, key=lambda item: (item["f1_score"], item["accuracy"]))
    best_name = best_entry["model_name"]
    best_model = trained_models[best_name]

    Path(model_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(vectorizer_output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(model_output_path, "wb") as f:
        pickle.dump(best_model, f)
    with open(vectorizer_output_path, "wb") as f:
        pickle.dump(vectorizer, f)

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn_version,
        "dataset": {
            "raw_rows": int(len(raw_df)),
            "deduplicated": bool(deduplicate),
            "used_rows": int(len(df)),
            "positive_rows": int((df["Reviews"] == 1).sum()),
            "negative_rows": int((df["Reviews"] == 0).sum()),
            "train_rows": int(len(X_train_text)),
            "test_rows": int(len(X_test_text)),
            "vocabulary_size": int(len(vectorizer.vocabulary_)),
        },
        "best_model": best_name,
        "best_metrics": best_entry,
        "all_models": results,
    }

    with open(metrics_output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    report = train_and_evaluate()
    print(json.dumps(report, indent=2))
