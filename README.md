# End-to-End Movie Recommendation System

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Framework-Flask%203.x-black.svg)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

## 1. Project Overview

The **End-to-End Movie Recommendation System** is a full-stack machine learning web application that combines **content-based movie filtering** with **NLP-based user review sentiment analysis**. Given a movie title, the application recommends top-10 similar movies using vector space similarity over cast, director, and genre metadata, enriches the movie view with TMDB metadata (or an automatic offline dataset fallback), scrapes available IMDb user reviews, and classifies each review as positive (`Good`) or negative (`Bad`).

## 2. Problem Statement

Streaming and movie catalogs contain thousands of titles, making manual discovery time-consuming. Furthermore, raw star ratings alone do not capture nuanced viewer feedback expressed in text reviews. Users benefit from an integrated system that recommends similar titles based on creative attributes (director, cast, genres) while summarizing the sentiment polarity of audience reviews.

## 3. Project Motivation

- Demonstrate an end-to-end data science workflow spanning exploratory data analysis (EDA), text vectorization, supervised NLP classification, RESTful web serving, and automated testing.
- Rectify common real-world engineering and ML pitfalls—including hardcoded local paths, exposed client-side API keys, data leakage in train/test splits, cross-version pickle incompatibilities, and brittle web scraping—into a reproducible, production-structured repository.

## 4. Objectives

1. Deliver accurate top-10 content-based movie recommendations with normalized title matching and fuzzy fallback.
2. Train and evaluate multiple binary sentiment classifiers on labeled movie reviews without train-test data leakage.
3. Provide a responsive Flask + JavaScript web interface with autocomplete search, cast detail modals, and sentiment-labeled review tables.
4. Ensure full offline resilience when optional external APIs (TMDB / IMDb) are unavailable or unconfigured.

## 5. Key Features

- **Content-Based Recommendations**: Vectorizes combined metadata (`director_name`, `actor_1_name`, `actor_2_name`, `actor_3_name`, `genres`) using `CountVectorizer` and computes row-wise cosine similarity across 6,010 movies (plus a secondary `TfidfVectorizer` recommender over the 4,803-row TMDB 5000 dataset).
- **Title Normalization & Fuzzy Matching**: Cleans 106 raw titles containing trailing non-breaking spaces (`\xa0`) and uses `difflib.get_close_matches` for typo-tolerant matching.
- **Leak-Free Sentiment Classification**: Benchmarks `LogisticRegression`, `SVC`, `RandomForestClassifier`, and `MultinomialNB` on deduplicated reviews using TF-IDF features fit strictly on training data.
- **Server-Side TMDB Proxy & Offline Fallback**: Keeps `TMDB_API_KEY` secure on the server (`os.getenv`), fetches cast and poster details concurrently via `ThreadPoolExecutor`, and falls back to `movies.csv` / `main_data.csv` offline metadata when no API key is configured.
- **Resilient IMDb Review Scraping & Sentiment API**: Handles network errors, HTTP blocks, and missing IMDb IDs gracefully, and provides a direct `POST /api/sentiment` endpoint.

## 6. Technologies and Frameworks

- **Backend & Web**: Python 3.12, Flask 3.x, Gunicorn, Jinja2, python-dotenv
- **Machine Learning & NLP**: scikit-learn, NumPy, SciPy, Pandas, NLTK (`ENGLISH_STOP_WORDS` fallback)
- **Web Scraping & HTTP**: Requests, BeautifulSoup4, lxml
- **Frontend**: HTML5, CSS3, Bootstrap 4, jQuery 3.5, `@tarekraafat/autocomplete.js`
- **Testing & Containerization**: Pytest, Docker

## 7. System Architecture

```text
Browser UI (home.html + autocomplete.js + recommend.js)
   │
   ├── GET  /                    ──► Autocomplete movie suggestions (5,975 unique titles)
   ├── POST /api/movie-bundle    ──► ContentBasedRecommender (CountVectorizer + Cosine Similarity)
   │                                    └── TMDBClient (server-side) OR local movies.csv fallback
   ├── POST /recommend           ──► IMDb Scraper + SentimentAnalyzer (TF-IDF + LogisticRegression)
   │                                    └── Renders recommend.html fragment
   ├── POST /similarity          ──► Returns "---"-delimited top-10 similar titles
   ├── POST /api/sentiment       ──► Direct JSON sentiment classification endpoint
   └── GET  /health              ──► Health check & indexed dataset status
```

See [ARCHITECTURE.md](docs/technical-documentation/ARCHITECTURE.md) for detailed component design.

## 8. Complete Folder Structure

```text
End-to-End-Movie-Recommendation-System/
├── README.md
├── LICENSE
├── .gitignore
├── .dvcignore
├── .env.example
├── Dockerfile
├── requirements.txt
├── requirements-dev.txt
├── pytest.ini
├── app.py
│
├── data/
│   ├── raw/
│   │   ├── main_data.csv
│   │   ├── movies.csv
│   │   └── reviews.txt
│   └── processed/
│
├── models/
│   ├── sentiment_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── model_metrics.json
│
├── notebooks/
│   ├── Exploratory_Data_Analysis.ipynb
│   ├── Movie_Recommendation_System.ipynb
│   └── Sentimental_Analysis_on_Reviews.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── recommender.py
│   │   ├── sentiment.py
│   │   └── train_sentiment.py
│   ├── services/
│   │   ├── __init__.py
│   │   ├── imdb_scraper.py
│   │   └── tmdb_client.py
│   └── utils/
│       ├── __init__.py
│       └── text_processing.py
│
├── static/
│   ├── autocomplete.js
│   ├── recommend.js
│   ├── style.css
│   └── image.jpg
│
├── templates/
│   ├── home.html
│   └── recommend.html
│
├── scripts/
│   ├── train_models.py
│   └── verify_pipeline.py
│
├── tests/
│   ├── __init__.py
│   ├── test_app.py
│   ├── test_data_loader.py
│   ├── test_recommender.py
│   ├── test_sentiment.py
│   └── test_services.py
│
├── docs/
│   ├── technical-documentation/
│   │   ├── ARCHITECTURE.md
│   │   └── original_README.md
│   └── reports/
│       └── TECHNICAL_AUDIT_REPORT.pdf
│
└── resume/
    ├── Divahar_Rajamani_Movie_Recommendation_Resume.pdf
    └── Divahar_Rajamani_Movie_Recommendation_Resume.docx
```

## 9. Project Workflow

1. **Data Loading & Cleaning (`src/data/loader.py`)**: Load `main_data.csv`, `movies.csv`, and `reviews.txt`; normalize non-breaking spaces in movie titles and deduplicate exact duplicate comments before sentiment training.
2. **Model Training (`scripts/train_models.py`)**: Split deduplicated reviews (80/20 stratified), fit `TfidfVectorizer` on `X_train` only, train 4 candidate classifiers, and persist the top-performing model and metrics JSON.
3. **Recommendation & Enrichment (`app.py`)**: Serve autocomplete suggestions, compute top-10 similar titles via cosine similarity, enrich metadata via TMDB (or offline fallback), and classify IMDb reviews.
4. **Testing & Verification (`tests/`)**: Validate data cleaning, recommender accuracy/edge cases, leak-free training, mocked TMDB/IMDb service resilience, and Flask endpoints.

## 10. Methodology & Algorithms

### Content-Based Recommendation
- **Primary (`ContentBasedRecommender`)**: Transforms `main_data.csv['comb']` (concatenated director, top 3 actors, and space-separated genres) into term-frequency vectors via `CountVectorizer`. For a queried movie index $i$, cosine similarity is computed row-wise against the sparse matrix:
  $$\text{sim}(i, j) = \frac{\mathbf{v}_i \cdot \mathbf{v}_j}{\|\mathbf{v}_i\| \, \|\mathbf{v}_j\|}$$
  The top 10 highest-scoring distinct titles (excluding the query itself) are returned.
- **Secondary (`TmdbTfidfRecommender`)**: Applies `TfidfVectorizer` over `genres`, `keywords`, `tagline`, `cast`, and `director` from `movies.csv` with `difflib.get_close_matches` lookup.

### Sentiment Analysis
- **Vectorization**: `TfidfVectorizer(use_idf=True, lowercase=True, strip_accents="ascii", stop_words=...)` fit strictly on the training split (`1,032` samples, `1,690` vocabulary terms).
- **Model Selection**: Compares `LogisticRegression`, linear `SVC`, `RandomForestClassifier`, and `MultinomialNB` on the `259` held-out test reviews using Accuracy, Precision, Recall, and F1-Score.

## 11. Dataset Information

| Dataset | File | Records | Columns / Format | Notes |
|---|---|---|---|---|
| Primary Movie Features | `data/raw/main_data.csv` | 6,010 rows (5,975 unique normalized titles) | 7 categorical columns (`director_name`, `actor_1_name`, `actor_2_name`, `actor_3_name`, `genres`, `movie_title`, `comb`) | 106 raw titles contained trailing `\xa0` whitespace; cleaned at load time |
| TMDB 5000 Metadata | `data/raw/movies.csv` | 4,803 rows | 24 columns (`title`, `genres`, `keywords`, `tagline`, `cast`, `director`, `overview`, `vote_average`, etc.) | Used by `TmdbTfidfRecommender` and offline metadata fallback |
| Labeled Movie Reviews | `data/raw/reviews.txt` | 6,918 parsed rows (`1,291` unique after deduplication) | Tab-separated binary label (`1` / `0`) and review text | Deduplicated set contains `732` positive (`1`) and `559` negative (`0`) reviews |

## 12. Installation & Dependency Setup

```bash
git clone https://github.com/turbodeva64-spec/End-to-End-Movie-Recommendation-System.git
cd End-to-End-Movie-Recommendation-System

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
# Optional (for running tests and regenerating PDF/DOCX reports):
pip install -r requirements-dev.txt
```

## 13. Environment Configuration

Copy `.env.example` to `.env` and configure your TMDB v3 API key if online poster/cast enrichment is desired:

```bash
cp .env.example .env
```

```env
TMDB_API_KEY=your_tmdb_v3_api_key_here
FLASK_HOST=0.0.0.0
PORT=5000
FLASK_DEBUG=false
REQUEST_TIMEOUT=8.0
```

> **Note:** If `TMDB_API_KEY` is omitted or left unset, the application automatically runs in **Offline Metadata Mode**, using `movies.csv` and `main_data.csv` for recommendations and movie metadata.

## 14. Execution Instructions

### 1. Train the Sentiment Model
```bash
python scripts/train_models.py
```

### 2. Run the End-to-End Verification Script
```bash
python scripts/verify_pipeline.py
```

### 3. Start the Flask Web Application
```bash
python app.py
```
Open `http://127.0.0.1:5000` in your browser.

### 4. Run with Docker
```bash
docker build -t movie-recommendation-system .
docker run -p 5000:5000 --env-file .env movie-recommendation-system
```

## 15. Testing Instructions

Run the automated test suite (`pytest`):

```bash
pytest
```

## 16. Example Inputs and Outputs

### Recommendation Query (`POST /similarity`)
- **Input:** `name=Avatar`
- **Top 5 Returned Titles:** `aliens`, `mystery men`, `deep rising`, `dragonball: evolution`, `terminator 2: judgment day`

### Sentiment Prediction (`POST /api/sentiment`)
- **Input:** `{"review": "The movie was awesome and I loved it."}`
- **Output:** `{"confidence": 0.9911, "label": "Good", "prediction": 1}`

- **Input:** `{"review": "Boring plot, terrible acting, complete waste of time."}`
- **Output:** `{"confidence": 0.794, "label": "Bad", "prediction": 0}`

## 17. Verified Results and Evaluation Metrics

All metrics below were measured on the **deduplicated, leak-free** 80/20 stratified split of `reviews.txt` (`1,032` training / `259` test reviews; `scikit-learn==1.10.0`, `random_state=42`, stored in [`models/model_metrics.json`](models/model_metrics.json)):

| Model | Accuracy | Precision | Recall | F1-Score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|
| **LogisticRegression (Selected)** | **0.9730** | **0.9605** | **0.9932** | **0.9766** | `[[106, 6], [1, 146]]` |
| SVC (linear kernel) | 0.9653 | 0.9481 | 0.9932 | 0.9701 | `[[104, 8], [1, 146]]` |
| RandomForestClassifier | 0.9614 | 0.9597 | 0.9728 | 0.9662 | `[[106, 6], [4, 143]]` |
| MultinomialNB | 0.9382 | 0.9068 | 0.9932 | 0.9481 | `[[97, 15], [1, 146]]` |

## 18. Visualization & Documentation Artifacts

- **Notebooks**: Rectified EDA, TF-IDF Recommender, and Leak-Free Sentiment Analysis notebooks in [`notebooks/`](notebooks/).
- **Technical Audit Report**: [`docs/reports/TECHNICAL_AUDIT_REPORT.pdf`](docs/reports/TECHNICAL_AUDIT_REPORT.pdf)
- **Project-Specific Resume**: [`resume/Divahar_Rajamani_Movie_Recommendation_Resume.pdf`](resume/Divahar_Rajamani_Movie_Recommendation_Resume.pdf) and [DOCX](resume/Divahar_Rajamani_Movie_Recommendation_Resume.docx)

## 19. Limitations

- **Narrow Sentiment Corpus Vocabulary**: `reviews.txt` contains 1,291 unique sentences concentrated around a small set of titles (*The Da Vinci Code*, *Harry Potter*, *Mission Impossible*, *Brokeback Mountain*), yielding a 1,690-term vocabulary; out-of-domain adjectives not seen during training receive weaker or neutral-leaning probabilities.
- **Content-Based Cold Start**: Recommendations rely solely on static metadata (director, top 3 cast, genres) without collaborative user-rating signals.
- **IMDb Scraping Fragility**: Live IMDb HTML pages may block automated HTTP requests or alter DOM markup; the scraper catches failures gracefully rather than crashing.
- **Title Ambiguity for Remakes**: `main_data.csv` does not include release year, so duplicate titles (e.g., *Aladdin*, *Dune*) resolve to the first indexed entry.

## 20. Future Improvements

- Train the sentiment classifier on a larger, multi-domain movie review corpus (e.g., IMDb 50k reviews) or fine-tuned transformer embeddings.
- Incorporate release years and TMDB IDs into `main_data.csv` to disambiguate remakes.
- Add hybrid collaborative filtering when user interaction/rating logs are available.
- Replace direct IMDb HTML scraping with official APIs or licensed review datasets.

## 21. Contributing

1. Fork the repository.
2. Create a feature branch (`git checkout -b feature/your-feature`).
3. Add or update unit tests in `tests/` and verify `pytest` passes.
4. Commit your changes and open a Pull Request.

## 22. License

Distributed under the **GNU General Public License v3.0**. See [`LICENSE`](LICENSE) for details.

---

### About the Author

**Divahar Rajamani**  
BSc Data Science Student

GitHub: turbodeva64-spec

LinkedIn:  
https://www.linkedin.com/in/divahar-rajamani-193b87419
