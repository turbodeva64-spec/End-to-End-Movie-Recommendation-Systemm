"""Integration tests for Flask routes and end-to-end API flows."""

from __future__ import annotations

import json
from unittest.mock import patch

from app import create_app
from src.models.recommender import NOT_FOUND_MESSAGE
from src.services.tmdb_client import TMDBClient


def _make_test_client():
    app = create_app(tmdb_client=TMDBClient(api_key=""))
    app.config["TESTING"] = True
    return app.test_client()


def test_home_and_health_routes() -> None:
    client = _make_test_client()
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Movie Recommendation System" in resp.data

    health = client.get("/health")
    assert health.status_code == 200
    data = health.get_json()
    assert data["status"] == "ok"
    assert data["movies_indexed"] == 6010


def test_similarity_endpoint() -> None:
    client = _make_test_client()
    ok_resp = client.post("/similarity", data={"name": "Avatar"})
    assert ok_resp.status_code == 200
    recs = ok_resp.data.decode("utf-8").split("---")
    assert len(recs) == 10

    miss_resp = client.post("/similarity", data={"name": "nonexistent_movie_xyz_999"})
    assert miss_resp.status_code == 200
    assert miss_resp.data.decode("utf-8") == NOT_FOUND_MESSAGE


def test_movie_bundle_offline_fallback() -> None:
    client = _make_test_client()
    resp = client.post("/api/movie-bundle", json={"title": "Avatar"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["found"] is True
    assert data["tmdb_available"] is False
    assert len(data["rec_movies"]) == 10


def test_recommend_render_and_sentiment_endpoint() -> None:
    client = _make_test_client()
    with patch("app.scrape_imdb_reviews", return_value=(["Awesome movie! Loved it."], "ok")):
        resp = client.post(
            "/recommend",
            data={
                "title": "Avatar",
                "imdb_id": "tt0499549",
                "poster": "",
                "genres": "Action, Sci-Fi",
                "overview": "Test overview",
                "rating": "7.9",
                "vote_count": "1,000",
                "release_date": "Dec 18 2009",
                "runtime": "2 hour(s) 42 min(s)",
                "status": "Released",
                "rec_movies": json.dumps(["aliens", "john carter"]),
                "rec_posters": json.dumps(["", ""]),
                "cast_ids": json.dumps([1]),
                "cast_names": json.dumps(["Sam Worthington"]),
                "cast_chars": json.dumps(["Jake Sully"]),
                "cast_profiles": json.dumps([""]),
                "cast_bdays": json.dumps(["Aug 02 1976"]),
                "cast_bios": json.dumps(["Australian actor."]),
                "cast_places": json.dumps(["Godalming, UK"]),
            },
        )
    assert resp.status_code == 200
    assert b"Awesome movie! Loved it." in resp.data
    assert b"RECOMMENDED MOVIES FOR YOU" in resp.data

    sent_resp = client.post("/api/sentiment", json={"review": "This film was awesome and brilliant"})
    assert sent_resp.status_code == 200
    assert sent_resp.get_json()["label"] == "Good"
