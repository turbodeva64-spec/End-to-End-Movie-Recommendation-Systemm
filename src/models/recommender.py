"""Content-based movie recommendation engines."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import MAIN_DATA_PATH, MOVIES_DATA_PATH
from src.data.loader import load_main_data, load_movies_metadata
from src.utils.text_processing import normalize_title


NOT_FOUND_MESSAGE = (
    "Sorry! The movie you requested is not in our database. "
    "Please check the spelling or try with some other movies"
)


@dataclass
class RecommendationResult:
    """Structured recommendation output."""

    found: bool
    matched_title: str | None
    recommendations: list[str]
    message: str = ""


class ContentBasedRecommender:
    """Content-based recommender over ``main_data.csv`` using CountVectorizer and cosine similarity.

    Unlike the original implementation that recomputed a dense 6010x6010 matrix
    on every request, this class vectorizes the corpus once and computes
    row-wise cosine similarity against the sparse count matrix per query.
    """

    def __init__(self, data_path: Path = MAIN_DATA_PATH) -> None:
        self.data_path = Path(data_path)
        self.data: pd.DataFrame = load_main_data(self.data_path)
        self.vectorizer = CountVectorizer()
        self.count_matrix = self.vectorizer.fit_transform(self.data["comb"])
        self._title_to_index: dict[str, int] = {}
        for idx, title in enumerate(self.data["movie_title"]):
            if title not in self._title_to_index:
                self._title_to_index[title] = idx
        self._all_titles: list[str] = list(self._title_to_index.keys())

    def get_suggestions(self) -> list[str]:
        """Return formatted unique movie titles for frontend autocomplete."""
        return [title.title() for title in self._all_titles]

    def _resolve_title(self, query: str, fuzzy_fallback: bool = True) -> str | None:
        norm = normalize_title(query)
        if not norm:
            return None
        if norm in self._title_to_index:
            return norm
        if fuzzy_fallback:
            matches = difflib.get_close_matches(norm, self._all_titles, n=1, cutoff=0.8)
            if matches:
                return matches[0]
        return None

    def recommend(
        self,
        movie_title: str,
        top_n: int = 10,
        fuzzy_fallback: bool = True,
    ) -> RecommendationResult:
        """Return top-N content-similar movies for ``movie_title``."""
        resolved = self._resolve_title(movie_title, fuzzy_fallback=fuzzy_fallback)
        if resolved is None:
            return RecommendationResult(
                found=False,
                matched_title=None,
                recommendations=[],
                message=NOT_FOUND_MESSAGE,
            )

        idx = self._title_to_index[resolved]
        scores = cosine_similarity(self.count_matrix[idx], self.count_matrix).ravel()
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)

        recommendations: list[str] = []
        seen: set[str] = {resolved}
        for candidate_idx, _score in ranked:
            if candidate_idx == idx:
                continue
            candidate_title = str(self.data.iloc[candidate_idx]["movie_title"])
            if candidate_title in seen:
                continue
            seen.add(candidate_title)
            recommendations.append(candidate_title)
            if len(recommendations) >= top_n:
                break

        return RecommendationResult(
            found=True,
            matched_title=resolved,
            recommendations=recommendations,
        )


class TmdbTfidfRecommender:
    """Content-based recommender over ``movies.csv`` using TF-IDF and cosine similarity.

    Implements and fixes the experimental pipeline from
    ``Movie Recommendation System.ipynb`` and also provides local movie
    metadata lookup when the TMDB API is unavailable.
    """

    SELECTED_FEATURES = ("genres", "keywords", "tagline", "cast", "director")

    def __init__(self, data_path: Path = MOVIES_DATA_PATH) -> None:
        self.data_path = Path(data_path)
        self.data: pd.DataFrame = load_movies_metadata(self.data_path)
        combined = (
            self.data["genres"]
            + " "
            + self.data["keywords"]
            + " "
            + self.data["tagline"]
            + " "
            + self.data["cast"]
            + " "
            + self.data["director"]
        )
        self.vectorizer = TfidfVectorizer()
        self.tfidf_matrix = self.vectorizer.fit_transform(combined)
        self._title_to_index: dict[str, int] = {}
        for idx, title in enumerate(self.data.get("normalized_title", [])):
            if title and title not in self._title_to_index:
                self._title_to_index[title] = idx
        self._all_titles: list[str] = list(self._title_to_index.keys())

    def recommend(self, movie_title: str, top_n: int = 10) -> RecommendationResult:
        """Return top-N TF-IDF similar movies from the TMDB 5000 dataset."""
        norm = normalize_title(movie_title)
        if not norm:
            return RecommendationResult(False, None, [], NOT_FOUND_MESSAGE)

        matched = norm if norm in self._title_to_index else None
        if matched is None:
            close = difflib.get_close_matches(norm, self._all_titles, n=1, cutoff=0.75)
            matched = close[0] if close else None

        if matched is None:
            return RecommendationResult(False, None, [], NOT_FOUND_MESSAGE)

        idx = self._title_to_index[matched]
        scores = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)

        recs: list[str] = []
        for candidate_idx, _ in ranked:
            if candidate_idx == idx:
                continue
            recs.append(str(self.data.iloc[candidate_idx]["title"]))
            if len(recs) >= top_n:
                break

        return RecommendationResult(True, str(self.data.iloc[idx]["title"]), recs)

    def get_local_metadata(self, movie_title: str) -> dict[str, Any] | None:
        """Lookup offline metadata for a movie from ``movies.csv`` if present."""
        norm = normalize_title(movie_title)
        idx = self._title_to_index.get(norm)
        if idx is None and "normalized_original_title" in self.data.columns:
            matches = self.data.index[self.data["normalized_original_title"] == norm].tolist()
            if matches:
                idx = int(matches[0])
        if idx is None:
            return None
        row = self.data.iloc[idx]
        return {
            "title": str(row.get("title", movie_title)),
            "overview": str(row.get("overview", "")) or "Overview unavailable offline.",
            "genres": str(row.get("genres", "")) or "N/A",
            "vote_average": row.get("vote_average", "N/A"),
            "vote_count": int(row.get("vote_count", 0)) if pd.notna(row.get("vote_count")) else 0,
            "release_date": str(row.get("release_date", "")) or "N/A",
            "runtime": row.get("runtime", None),
            "status": str(row.get("status", "")) or "Released",
            "cast_raw": str(row.get("cast", "")),
            "director": str(row.get("director", "")),
        }
