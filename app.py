"""Flask web application for the Movie Recommendation & Sentiment Analysis System."""

from __future__ import annotations

from typing import Any

from flask import Flask, jsonify, render_template, request

from src.config import FLASK_DEBUG, FLASK_HOST, FLASK_PORT, SENTIMENT_MODEL_PATH, VECTORIZER_PATH
from src.models.recommender import ContentBasedRecommender, NOT_FOUND_MESSAGE, TmdbTfidfRecommender
from src.models.sentiment import SentimentAnalyzer
from src.models.train_sentiment import train_and_evaluate
from src.services.imdb_scraper import scrape_imdb_reviews
from src.services.tmdb_client import TMDBClient
from src.utils.text_processing import format_runtime, parse_json_list


def _ensure_sentiment_artifacts() -> None:
    if not SENTIMENT_MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        train_and_evaluate()


def create_app(
    recommender: ContentBasedRecommender | None = None,
    metadata_recommender: TmdbTfidfRecommender | None = None,
    sentiment_analyzer: SentimentAnalyzer | None = None,
    tmdb_client: TMDBClient | None = None,
) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)

    if sentiment_analyzer is None:
        _ensure_sentiment_artifacts()
        sentiment_analyzer = SentimentAnalyzer()

    rec_engine = recommender or ContentBasedRecommender()
    meta_engine = metadata_recommender or TmdbTfidfRecommender()
    tmdb = tmdb_client or TMDBClient()

    app.extensions["recommender"] = rec_engine
    app.extensions["metadata_recommender"] = meta_engine
    app.extensions["sentiment_analyzer"] = sentiment_analyzer
    app.extensions["tmdb_client"] = tmdb

    @app.route("/", methods=["GET"])
    @app.route("/home", methods=["GET"])
    def home() -> str:
        suggestions = rec_engine.get_suggestions()
        return render_template(
            "home.html",
            suggestions=suggestions,
            tmdb_configured=tmdb.is_configured,
        )

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify(
            {
                "status": "ok",
                "movies_indexed": len(rec_engine.data),
                "tmdb_configured": tmdb.is_configured,
            }
        )

    @app.route("/similarity", methods=["POST"])
    def similarity():
        movie = request.form.get("name") or (request.get_json(silent=True) or {}).get("name", "")
        result = rec_engine.recommend(movie)
        if not result.found:
            return result.message or NOT_FOUND_MESSAGE
        return "---".join(result.recommendations)

    @app.route("/api/movie-bundle", methods=["POST"])
    def movie_bundle():
        payload = request.get_json(silent=True) or request.form
        query_title = str(payload.get("title", "")).strip()
        if not query_title:
            return jsonify({"found": False, "message": "Please enter a movie title."}), 400

        rec_result = rec_engine.recommend(query_title)
        if not rec_result.found:
            return jsonify({"found": False, "message": rec_result.message}), 404

        matched_title = rec_result.matched_title or query_title
        bundle = tmdb.fetch_movie_bundle(query_title, rec_result.recommendations)

        if not bundle.get("tmdb_available"):
            local_meta = meta_engine.get_local_metadata(matched_title) or meta_engine.get_local_metadata(
                query_title
            )
            row_matches = rec_engine.data[rec_engine.data["movie_title"] == matched_title]
            row = row_matches.iloc[0] if not row_matches.empty else None

            fallback_actors = []
            if row is not None:
                for col in ("actor_1_name", "actor_2_name", "actor_3_name"):
                    actor = str(row[col]).strip()
                    if actor and actor.lower() != "unknown":
                        fallback_actors.append(actor)

            bundle = {
                "tmdb_available": False,
                "fallback_reason": bundle.get("reason", "Offline local dataset mode"),
                "imdb_id": "",
                "title": (local_meta or {}).get("title") or matched_title.title(),
                "poster": "",
                "overview": (local_meta or {}).get("overview")
                or (
                    f"Directed by {row['director_name']}. "
                    if row is not None and row["director_name"] != "unknown"
                    else ""
                )
                + (
                    f"Featuring {', '.join(fallback_actors)}."
                    if fallback_actors
                    else "Offline metadata loaded from local dataset."
                ),
                "genres": (local_meta or {}).get("genres")
                or (str(row["genres"]) if row is not None else "N/A"),
                "rating": (local_meta or {}).get("vote_average", "N/A"),
                "vote_count": f"{(local_meta or {}).get('vote_count', 0):,}",
                "release_date": (local_meta or {}).get("release_date", "N/A"),
                "runtime": format_runtime((local_meta or {}).get("runtime")),
                "status": (local_meta or {}).get("status", "Released"),
                "cast_ids": list(range(1, len(fallback_actors) + 1)),
                "cast_names": fallback_actors,
                "cast_chars": ["Featured Cast" for _ in fallback_actors],
                "cast_profiles": ["" for _ in fallback_actors],
                "cast_bdays": ["N/A" for _ in fallback_actors],
                "cast_bios": ["Biography requires TMDB_API_KEY configuration." for _ in fallback_actors],
                "cast_places": ["N/A" for _ in fallback_actors],
                "rec_movies": rec_result.recommendations,
                "rec_posters": ["" for _ in rec_result.recommendations],
            }

        bundle["found"] = True
        return jsonify(bundle)

    @app.route("/recommend", methods=["POST"])
    def recommend() -> str:
        form = request.form
        title = form.get("title", "")
        imdb_id = form.get("imdb_id", "")
        poster = form.get("poster", "")
        genres = form.get("genres", "N/A")
        overview = form.get("overview", "")
        vote_average = form.get("rating", "N/A")
        vote_count = form.get("vote_count", "0")
        release_date = form.get("release_date", "N/A")
        runtime = form.get("runtime", "N/A")
        status = form.get("status", "Released")

        rec_movies = [str(m) for m in parse_json_list(form.get("rec_movies"))]
        rec_posters = [str(p) for p in parse_json_list(form.get("rec_posters"))]
        cast_ids = [str(c) for c in parse_json_list(form.get("cast_ids"))]
        cast_names = [str(c) for c in parse_json_list(form.get("cast_names"))]
        cast_chars = [str(c) for c in parse_json_list(form.get("cast_chars"))]
        cast_profiles = [str(c) for c in parse_json_list(form.get("cast_profiles"))]
        cast_bdays = [str(c) for c in parse_json_list(form.get("cast_bdays"))]
        cast_bios = [str(c) for c in parse_json_list(form.get("cast_bios"))]
        cast_places = [str(c) for c in parse_json_list(form.get("cast_places"))]

        movie_cards: list[dict[str, str]] = []
        for idx, rec_title in enumerate(rec_movies):
            rec_poster = rec_posters[idx] if idx < len(rec_posters) else ""
            movie_cards.append({"title": rec_title, "poster": rec_poster})

        casts: dict[str, list[Any]] = {}
        cast_details: dict[str, list[Any]] = {}
        for idx, name in enumerate(cast_names):
            cid = cast_ids[idx] if idx < len(cast_ids) else str(idx)
            char = cast_chars[idx] if idx < len(cast_chars) else "N/A"
            profile = cast_profiles[idx] if idx < len(cast_profiles) else ""
            bday = cast_bdays[idx] if idx < len(cast_bdays) else "N/A"
            place = cast_places[idx] if idx < len(cast_places) else "N/A"
            bio = cast_bios[idx] if idx < len(cast_bios) else "Biography not available."
            casts[name] = [cid, char, profile]
            cast_details[name] = [cid, profile, bday, place, bio]

        raw_reviews, review_status = scrape_imdb_reviews(imdb_id)
        movie_reviews = sentiment_analyzer.predict_reviews(raw_reviews)

        return render_template(
            "recommend.html",
            title=title,
            poster=poster,
            overview=overview,
            vote_average=vote_average,
            vote_count=vote_count,
            release_date=release_date,
            runtime=runtime,
            status=status,
            genres=genres,
            movie_cards=movie_cards,
            reviews=movie_reviews,
            review_status=review_status,
            casts=casts,
            cast_details=cast_details,
        )

    @app.route("/api/sentiment", methods=["POST"])
    def analyze_sentiment():
        payload = request.get_json(silent=True) or request.form
        review_text = str(payload.get("review", "")).strip()
        if not review_text:
            return jsonify({"error": "Missing 'review' text"}), 400
        result = sentiment_analyzer.predict_with_confidence(review_text)
        return jsonify(result)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=FLASK_DEBUG, host=FLASK_HOST, port=FLASK_PORT)
