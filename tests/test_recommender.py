"""Tests for content-based recommendation engines."""

from __future__ import annotations

from src.models.recommender import ContentBasedRecommender, NOT_FOUND_MESSAGE, TmdbTfidfRecommender


def test_content_based_recommender_exact_and_nbsp_titles() -> None:
    rec = ContentBasedRecommender()
    for title in ("Avatar", "avatar", "Hannibal", "Daredevil"):
        result = rec.recommend(title, top_n=10)
        assert result.found is True
        assert len(result.recommendations) == 10
        assert result.matched_title not in result.recommendations


def test_content_based_recommender_fuzzy_match() -> None:
    rec = ContentBasedRecommender()
    result = rec.recommend("The Dark Knght Rises", top_n=5)
    assert result.found is True
    assert result.matched_title == "the dark knight rises"
    assert len(result.recommendations) == 5


def test_content_based_recommender_unknown_movie() -> None:
    rec = ContentBasedRecommender()
    result = rec.recommend("xyzz_nonexistent_movie_99999")
    assert result.found is False
    assert result.message == NOT_FOUND_MESSAGE
    assert result.recommendations == []


def test_tmdb_tfidf_recommender_and_local_metadata() -> None:
    rec = TmdbTfidfRecommender()
    result = rec.recommend("Avatar", top_n=5)
    assert result.found is True
    assert len(result.recommendations) == 5
    meta = rec.get_local_metadata("Avatar")
    assert meta is not None
    assert meta["title"] == "Avatar"
    assert "overview" in meta and len(meta["overview"]) > 10
