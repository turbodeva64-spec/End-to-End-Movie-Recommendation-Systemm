"""Server-side TMDB v3 API client with parallel lookups and safe fallback."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

import requests

from src.config import REQUEST_TIMEOUT, TMDB_API_KEY, TMDB_BASE_URL, TMDB_IMAGE_BASE_URL
from src.utils.text_processing import format_runtime


def _format_date(date_str: str | None) -> str:
    if not date_str:
        return "N/A"
    for fmt in ("%Y-%m-%d", "%Y"):
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.strftime("%b %d %Y") if fmt == "%Y-%m-%d" else date_str
        except ValueError:
            continue
    return str(date_str)


class TMDBClient:
    """Thread-safe server-side client for TMDB v3 metadata, cast, and posters."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = REQUEST_TIMEOUT,
    ) -> None:
        self.api_key = (api_key if api_key is not None else TMDB_API_KEY).strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        """Return True if a TMDB API key is configured in the environment."""
        return bool(self.api_key)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not self.is_configured:
            return None
        query = dict(params or {})
        query["api_key"] = self.api_key
        try:
            resp = requests.get(f"{TMDB_BASE_URL}{path}", params=query, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            return None

    def search_movie(self, query: str) -> dict[str, Any] | None:
        """Search TMDB for a movie by title and return the top match."""
        data = self._get("/search/movie", {"query": query})
        if not data:
            return None
        results = data.get("results") or []
        return results[0] if results else None

    def get_movie_details(self, movie_id: int) -> dict[str, Any] | None:
        """Fetch full TMDB movie details by numeric TMDB movie ID."""
        return self._get(f"/movie/{movie_id}")

    def get_movie_credits(self, movie_id: int, limit: int = 10) -> list[dict[str, Any]]:
        """Fetch up to ``limit`` billed cast members for a TMDB movie ID."""
        data = self._get(f"/movie/{movie_id}/credits")
        if not data:
            return []
        cast = data.get("cast") or []
        return cast[:limit]

    def get_person_details(self, person_id: int) -> dict[str, Any] | None:
        """Fetch TMDB person biography, birthday, and place of birth."""
        return self._get(f"/person/{person_id}")

    def get_poster_url(self, title: str) -> str:
        """Look up a movie poster URL by title, returning empty string if unavailable."""
        match = self.search_movie(title)
        if match and match.get("poster_path"):
            return f"{TMDB_IMAGE_BASE_URL}{match['poster_path']}"
        return ""

    def fetch_movie_bundle(
        self,
        query_title: str,
        recommended_titles: list[str],
        cast_limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch movie metadata, top cast details, and recommended posters in parallel."""
        if not self.is_configured:
            return {"tmdb_available": False, "reason": "TMDB_API_KEY not configured"}

        search_hit = self.search_movie(query_title)
        if not search_hit:
            return {"tmdb_available": False, "reason": "Movie not found on TMDB"}

        movie_id = int(search_hit["id"])
        details = self.get_movie_details(movie_id) or search_hit
        credits = self.get_movie_credits(movie_id, limit=cast_limit)

        cast_ids: list[int] = []
        cast_names: list[str] = []
        cast_chars: list[str] = []
        cast_profiles: list[str] = []

        for member in credits:
            cast_ids.append(int(member.get("id", 0)))
            cast_names.append(str(member.get("name", "Unknown")))
            cast_chars.append(str(member.get("character", "Unknown")))
            profile_path = member.get("profile_path")
            cast_profiles.append(
                f"{TMDB_IMAGE_BASE_URL}{profile_path}" if profile_path else ""
            )

        with ThreadPoolExecutor(max_workers=6) as pool:
            person_futures = [pool.submit(self.get_person_details, cid) for cid in cast_ids]
            poster_futures = [pool.submit(self.get_poster_url, rec) for rec in recommended_titles]
            person_results = [fut.result() for fut in person_futures]
            rec_posters = [fut.result() for fut in poster_futures]

        cast_bdays: list[str] = []
        cast_bios: list[str] = []
        cast_places: list[str] = []
        for pdata in person_results:
            if pdata:
                cast_bdays.append(_format_date(pdata.get("birthday")))
                cast_bios.append(str(pdata.get("biography") or "Biography not available."))
                cast_places.append(str(pdata.get("place_of_birth") or "N/A"))
            else:
                cast_bdays.append("N/A")
                cast_bios.append("Biography not available.")
                cast_places.append("N/A")

        genres_raw = details.get("genres") or []
        genres_str = ", ".join(g.get("name", "") for g in genres_raw if g.get("name")) or "N/A"
        poster_path = details.get("poster_path")
        vote_count = details.get("vote_count")

        return {
            "tmdb_available": True,
            "movie_id": movie_id,
            "imdb_id": details.get("imdb_id") or "",
            "title": details.get("title") or details.get("original_title") or query_title,
            "original_title": details.get("original_title") or query_title,
            "poster": f"{TMDB_IMAGE_BASE_URL}{poster_path}" if poster_path else "",
            "overview": details.get("overview") or "Overview not available.",
            "genres": genres_str,
            "rating": details.get("vote_average", "N/A"),
            "vote_count": f"{int(vote_count):,}" if isinstance(vote_count, (int, float)) else "0",
            "release_date": _format_date(details.get("release_date")),
            "runtime": format_runtime(details.get("runtime")),
            "status": details.get("status") or "Released",
            "cast_ids": cast_ids,
            "cast_names": cast_names,
            "cast_chars": cast_chars,
            "cast_profiles": cast_profiles,
            "cast_bdays": cast_bdays,
            "cast_bios": cast_bios,
            "cast_places": cast_places,
            "rec_movies": recommended_titles,
            "rec_posters": rec_posters,
        }
