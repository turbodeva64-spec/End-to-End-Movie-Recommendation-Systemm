"""End-to-end verification script for datasets, recommenders, and sentiment inference."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.recommender import ContentBasedRecommender, TmdbTfidfRecommender
from src.models.sentiment import SentimentAnalyzer


def main() -> None:
    rec = ContentBasedRecommender()
    print(f"[OK] Loaded main_data.csv: {len(rec.data)} rows, {len(rec.get_suggestions())} unique titles")

    for query in ("Avatar", "The Dark Knight Rises", "Hannibal", "Daredevil"):
        res = rec.recommend(query, top_n=5)
        assert res.found and len(res.recommendations) == 5, f"Failed query: {query}"
        print(f"  CountVectorizer Recs for '{query}' -> {res.recommendations}")

    tmdb_rec = TmdbTfidfRecommender()
    print(f"[OK] Loaded movies.csv: {len(tmdb_rec.data)} rows")
    res2 = tmdb_rec.recommend("avatar", top_n=5)
    assert res2.found and len(res2.recommendations) == 5
    print(f"  TF-IDF Recs for 'avatar' -> {res2.recommendations}")

    analyzer = SentimentAnalyzer()
    pos = analyzer.predict_with_confidence("The movie was awesome and I loved it.")
    neg = analyzer.predict_with_confidence("Boring plot, terrible acting, complete waste of time.")
    assert pos["label"] == "Good" and neg["label"] == "Bad"
    print(f"[OK] Sentiment sample (positive): {pos}")
    print(f"[OK] Sentiment sample (negative): {neg}")


if __name__ == "__main__":
    main()
