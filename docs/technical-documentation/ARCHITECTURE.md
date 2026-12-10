# System Architecture

## Overview

The **End-to-End Movie Recommendation System** combines two machine learning pipelines inside a modular Flask web application:

1. **Content-Based Movie Recommendation Engine (`src/models/recommender.py`)**:
   - **Primary Engine (`ContentBasedRecommender`)**: Operates on `data/raw/main_data.csv` (6,010 movie records). Normalizes titles (removing trailing non-breaking spaces `\xa0` and collapsing whitespace), builds a sparse bag-of-words representation over the combined `comb` feature (`director_name`, `actor_1_name`, `actor_2_name`, `actor_3_name`, `genres`) via `CountVectorizer`, and computes row-wise `cosine_similarity` per query against the sparse matrix. Supports exact normalized matching and `difflib` fuzzy matching fallback (`cutoff=0.8`).
   - **Secondary/Metadata Engine (`TmdbTfidfRecommender`)**: Operates on `data/raw/movies.csv` (4,803 TMDB 5000 records) using `TfidfVectorizer` over `genres`, `keywords`, `tagline`, `cast`, and `director`, and serves as an offline metadata fallback when `TMDB_API_KEY` is not configured.

2. **Review Sentiment Analysis Pipeline (`src/models/train_sentiment.py`, `src/models/sentiment.py`)**:
   - **Leak-Free Training**: Loads `data/raw/reviews.txt`, deduplicates exact duplicate comments (`6,918` raw parsed rows -> `1,291` unique reviews: `732` positive, `559` negative), performs a stratified 80/20 split (`1,032` train / `259` test), and fits `TfidfVectorizer` exclusively on the training split.
   - **Model Benchmarking**: Evaluates `RandomForestClassifier`, `LogisticRegression`, linear `SVC`, and `MultinomialNB`, persisting the best model (`LogisticRegression`) and vectorizer to `models/`.

3. **External Service Integration (`src/services/`)**:
   - **`TMDBClient`**: Server-side TMDB v3 client reading `TMDB_API_KEY` from environment variables (`.env`), fetching movie metadata, top cast details, and recommendation posters concurrently via `ThreadPoolExecutor`. Falls back gracefully to local metadata when unconfigured or unreachable.
   - **`scrape_imdb_reviews`**: Resilient BeautifulSoup scraper with browser headers, request timeouts, multi-selector support, and structured status codes (`ok`, `no_reviews`, `invalid_imdb_id`, `http_error`, `network_error`).

## Request Flow

1. `GET /` renders `templates/home.html` with autocomplete suggestions from `ContentBasedRecommender.get_suggestions()`.
2. User submits a movie title; `static/recommend.js` sends `POST /api/movie-bundle`.
3. Flask resolves recommendations via `ContentBasedRecommender.recommend()` and fetches TMDB metadata (or local offline fallback).
4. `static/recommend.js` posts the structured bundle to `POST /recommend`, which scrapes IMDb reviews (if `imdb_id` is available), scores each review with `SentimentAnalyzer`, and returns the rendered `templates/recommend.html` fragment.
5. `POST /api/sentiment` exposes direct JSON sentiment prediction for any review string, and `GET /health` reports system readiness.
