"""Tests for TMDB client and IMDb scraper resilience."""

from __future__ import annotations

from unittest.mock import Mock, patch

import requests

from src.services.imdb_scraper import scrape_imdb_reviews
from src.services.tmdb_client import TMDBClient


def test_tmdb_client_unconfigured_returns_graceful_fallback() -> None:
    client = TMDBClient(api_key="")
    assert client.is_configured is False
    bundle = client.fetch_movie_bundle("Avatar", ["Aliens"])
    assert bundle["tmdb_available"] is False


def test_tmdb_client_handles_short_cast_list() -> None:
    client = TMDBClient(api_key="dummy-key")
    with patch.object(client, "search_movie", return_value={"id": 100, "title": "Short Cast Film"}), \
         patch.object(client, "get_movie_details", return_value={
             "id": 100,
             "imdb_id": "tt0123456",
             "title": "Short Cast Film",
             "poster_path": "/abc.jpg",
             "overview": "Test overview",
             "genres": [{"name": "Drama"}],
             "vote_average": 7.5,
             "vote_count": 100,
             "release_date": "2020-01-01",
             "runtime": 95,
             "status": "Released",
         }), \
         patch.object(client, "get_movie_credits", return_value=[
             {"id": 1, "name": "Actor One", "character": "Lead", "profile_path": None},
             {"id": 2, "name": "Actor Two", "character": "Support", "profile_path": "/p2.jpg"},
         ]), \
         patch.object(client, "get_person_details", return_value={
             "birthday": "1990-05-05",
             "biography": "Bio text",
             "place_of_birth": "London",
         }), \
         patch.object(client, "get_poster_url", return_value=""):
        bundle = client.fetch_movie_bundle("Short Cast Film", ["Rec 1"])

    assert bundle["tmdb_available"] is True
    assert len(bundle["cast_names"]) == 2
    assert bundle["runtime"] == "1 hour(s) 35 min(s)"


def test_imdb_scraper_handles_invalid_and_network_errors() -> None:
    assert scrape_imdb_reviews("") == ([], "invalid_imdb_id")
    assert scrape_imdb_reviews("not-an-id") == ([], "invalid_imdb_id")

    with patch("src.services.imdb_scraper.requests.get", side_effect=requests.Timeout("timeout")):
        reviews, status = scrape_imdb_reviews("tt0499549")
        assert reviews == []
        assert status == "network_error"


def test_imdb_scraper_parses_html_reviews() -> None:
    mock_resp = Mock()
    mock_resp.status_code = 200
    mock_resp.text = """
    <html><body>
      <div class="text show-more__control">Amazing visual effects and story!</div>
      <div class="text show-more__control">A bit <b>slow</b> in the middle.</div>
    </body></html>
    """
    with patch("src.services.imdb_scraper.requests.get", return_value=mock_resp):
        reviews, status = scrape_imdb_reviews("tt0499549")
    assert status == "ok"
    assert len(reviews) == 2
    assert "A bit slow in the middle." in reviews
