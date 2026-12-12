# 🎬 MovieMind — End-to-End Movie Recommendation System

\<p align="center">   \<strong>An intelligent movie discovery platform powered by Machine Learning, NLP, and content-based recommendation.\</strong> \</p>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.12-blue?logo=python\&logoColor=white)" alt="Python 3.12"/>   \<img src="[https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)" alt="Flask"/>   \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn\&logoColor=white)" alt="Scikit-learn"/>   \<img src="[https://img.shields.io/badge/NLP-TF--IDF-green](https://img.shields.io/badge/NLP-TF--IDF-green)" alt="NLP"/>   \<img src="[https://img.shields.io/badge/License-GPL--3.0-blue](https://img.shields.io/badge/License-GPL--3.0-blue)" alt="GPL-3.0"/> \</p>

\<p align="center">
&#x20; \<a href="#-overview">Overview\</a> •
&#x20; \<a href="#-features">Features\</a> •
&#x20; \<a href="#-architecture">Architecture\</a> •
&#x20; \<a href="#-machine-learning">Machine Learning\</a> •
&#x20; \<a href="#-installation">Installation\</a> •
&#x20; \<a href="#-evaluation">Evaluation\</a>
\</p>

---

## 01. Project Overview

**MovieMind** is an end-to-end movie recommendation web application that combines content-based filtering, Natural Language Processing (NLP), sentiment classification, and external movie metadata services to improve the movie discovery experience.

Instead of relying exclusively on popularity or user ratings, the application analyzes movie characteristics to identify films with similar content. It also incorporates sentiment analysis to classify movie reviews into positive and negative categories.

The project brings together the complete machine-learning application workflow:

- Data loading, cleaning, and preprocessing.
- Exploratory Data Analysis (EDA).
- Text feature engineering.
- Content-based recommendation.
- Supervised sentiment classification.
- Model evaluation and serialization.
- Flask backend development.
- Frontend integration.
- External API communication.
- Automated testing.

**The objective:** Transform movie metadata and review text into an interactive application that helps users discover relevant films and understand audience sentiment.

## 02. Key Features

| Capability                      | Implementation                        |
| ------------------------------- | ------------------------------------- |
| Content-based recommendations   | CountVectorizer and cosine similarity |
| TF-IDF recommendation           | Metadata-based TF-IDF similarity      |
| Movie title matching            | Fuzzy matching with `difflib`         |
| Review sentiment classification | Trained supervised ML classifier      |
| Model comparison                | Four classification algorithms        |
| Movie metadata                  | TMDB API integration                  |
| Review retrieval                | IMDb review scraping                  |
| Offline metadata fallback       | Locally stored movie datasets         |
| Interactive interface           | Flask, JavaScript, HTML, CSS          |
| Automated testing               | Pytest                                |

### Movie Recommendation

- Find movies related to a selected title.
- Compare movie metadata using numerical text representations.
- Rank recommendations by cosine similarity.
- Return up to 10 similar movie titles.
- Handle imperfect title searches through fuzzy matching.

### Sentiment Analysis

- Process movie review text.
- Transform text using a fitted TF-IDF vectorizer.
- Predict positive or negative sentiment.
- Use a serialized machine-learning model for inference.
- Compare multiple classifiers using standard evaluation metrics.

### Movie Information Retrieval

- Retrieve movie information through TMDB.
- Retrieve available movie reviews through an IMDb scraping service.
- Use local datasets as fallback sources for supported information.

---

## 03. Application Preview

> Replace the placeholders below with screenshots of the actual running application.

\<p align="center">
&#x20; \<img src="docs/assets/home-page.png" width="85%" alt="MovieMind home page"/>
&#x20; \<br/>
&#x20; \<em>Home page — movie discovery interface\</em>
\</p>

\<p align="center">
&#x20; \<img src="docs/assets/recommendations.png" width="85%" alt="Movie recommendations"/>
&#x20; \<br/>
&#x20; \<em>Recommendation results — similar movie discovery\</em>
\</p>

\<p align="center">
&#x20; \<img src="docs/assets/movie-details.png" width="85%" alt="Movie details and sentiment"/>
&#x20; \<br/>
&#x20; \<em>Movie information and review sentiment\</em>
\</p>

---

## 04. System Architecture

The application uses a modular architecture that separates the presentation layer, Flask application, machine-learning components, data processing, and external services.

```mermaid
flowchart TB
    U[User] --> UI[Frontend Interface]
    UI --> APP[Flask Application]

    APP --> ROUTES[Application Routes]

    ROUTES --> REC[Recommendation Engine]
    ROUTES --> SENT[Sentiment Engine]
    ROUTES --> SERVICE[External Services]

    REC --> DATA[Movie Metadata]
    DATA --> COUNT[CountVectorizer]
    COUNT --> COS[Cosine Similarity]
    COS --> RESULTS[Top 10 Recommendations]

    SENT --> REVIEW[Review Text]
    REVIEW --> TFIDF[TF-IDF Vectorizer]
    TFIDF --> MODEL[Trained Classifier]
    MODEL --> PRED[Sentiment Prediction]

    SERVICE --> TMDB[TMDB API]
    SERVICE --> IMDB[IMDb Review Scraper]
    SERVICE --> LOCAL[Local Data Fallback]

    RESULTS --> RESPONSE[Application Response]
    PRED --> RESPONSE
    TMDB --> RESPONSE
    IMDB --> RESPONSE
    LOCAL --> RESPONSE

    RESPONSE --> UI
```

### Request Lifecycle

1. A user searches for a movie through the frontend.
2. JavaScript sends a request to the Flask backend.
3. The backend identifies the requested operation.
4. The recommendation engine computes movie similarity, or the sentiment engine processes review text.
5. Movie information is retrieved through external services or local fallback datasets where applicable.
6. Flask returns the result to the frontend.
7. The interface presents the available recommendations and movie information.

---

## 05. Machine Learning

The project contains two primary machine-learning workflows.

### A. Content-Based Movie Recommendation

**Implementation:** `src/models/recommender.py`

The recommendation system uses movie metadata to identify films with similar characteristics.

It includes two recommendation implementations.

#### 1. CountVectorizer-Based Recommender

The primary application recommender is implemented through the `ContentBasedRecommender` class.

It uses the combined `comb` feature from `main_data.csv`.

The feature represents available movie information such as:

- Director
- Main cast members
- Genres
- Other combined metadata

**Processing workflow:**

```text
Movie Metadata
      |
      v
Text Preprocessing
      |
      v
Combined Movie Features
      |
      v
CountVectorizer
      |
      v
Document-Term Matrix
      |
      v
Cosine Similarity
      |
      v
Similarity Ranking
      |
      v
Top 10 Recommendations
```

The CountVectorizer converts movie descriptions into numerical word-frequency vectors.

Cosine similarity measures the angle between two vectors:

[
\operatorname{cosine}(A,B)=
\frac{A\cdot B}{|A||B|}
]

A higher similarity score indicates greater overlap in the represented metadata.

The system also uses `difflib` to help identify movie titles when the user's search does not exactly match a stored title.

#### 2. TF-IDF-Based Recommender

The repository also contains a `TmdbTfidfRecommender` implementation.

It uses `TfidfVectorizer` to process richer movie metadata:

- Genres
- Keywords
- Tagline
- Cast
- Director

TF-IDF assigns weights to terms based on their importance within the dataset.

This helps distinguish informative terms from terms that appear frequently across many movies.

The resulting vectors are compared using cosine similarity.

**Implementation distinction:** The CountVectorizer-based recommender is the primary recommendation path used by the application. The TF-IDF implementation is an additional recommendation capability and metadata-processing workflow.

### B. Sentiment Analysis

**Training:** `src/models/train_sentiment.py`

**Inference:** `src/models/sentiment.py`

The sentiment analysis component classifies movie reviews into positive and negative sentiment categories.

#### NLP Pipeline

```text
Raw Movie Reviews
        |
        v
Data Cleaning
        |
        v
Duplicate Removal
        |
        v
Train-Test Split
        |
        v
TF-IDF Feature Extraction
        |
        v
Classifier Training
        |
        v
Model Evaluation
        |
        v
Best Model Selection
        |
        v
Model Serialization
        |
        v
Sentiment Prediction
```

#### Algorithms Compared

| Algorithm                 | Description                       |
| ------------------------- | --------------------------------- |
| Logistic Regression       | Linear classification model       |
| Support Vector Classifier | Maximum-margin classification     |
| Random Forest             | Ensemble of decision trees        |
| Multinomial Naive Bayes   | Probabilistic text classification |

The training pipeline selects the classifier using F1-score, with accuracy as the tie-breaker.

The selected classifier and fitted vectorizer are serialized for use by the Flask application.

Model artifacts:

```text
models/
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
└── model_metrics.json
```

---

## 06. Technology Stack

### Backend and Programming

- Python 3.12
- Flask
- Requests
- BeautifulSoup4

### Machine Learning and NLP

- Scikit-learn
- Pandas
- NumPy
- SciPy
- NLTK
- CountVectorizer
- TfidfVectorizer
- Cosine Similarity
- Logistic Regression
- Support Vector Classifier
- Random Forest
- Multinomial Naive Bayes

### Frontend

- HTML5
- CSS3
- JavaScript
- Bootstrap
- jQuery
- Jinja2

### External Services and Tools

- TMDB API
- IMDb review retrieval
- Pickle
- Pytest
- Docker
- Gunicorn
- Git and GitHub

---

## 07. Repository Structure

```text
End-to-End-Movie-Recommendation-Systemm/
│
├── app.py
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── Dockerfile
├── pytest.ini
├── .env.example
│
├── data/
│   ├── raw/
│   │   ├── main_data.csv
│   │   ├── movies.csv
│   │   └── reviews.txt
│   │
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
│   ├── config.py
│   │
│   ├── data/
│   │   └── loader.py
│   │
│   ├── models/
│   │   ├── recommender.py
│   │   ├── train_sentiment.py
│   │   └── sentiment.py
│   │
│   ├── services/
│   │   ├── tmdb_client.py
│   │   └── imdb_scraper.py
│   │
│   └── utils/
│       └── text_processing.py
│
├── scripts/
│   ├── train_models.py
│   └── verify_pipeline.py
│
├── tests/
│   ├── test_app.py
│   ├── test_data_loader.py
│   ├── test_recommender.py
│   ├── test_sentiment.py
│   └── test_services.py
│
├── templates/
│   ├── home.html
│   └── recommend.html
│
├── static/
│   ├── style.css
│   ├── autocomplete.js
│   ├── recommend.js
│   └── image.jpg
│
├── docs/
│   ├── technical-documentation/
│   └── reports/
│
└── resume/
```

### Important Modules

| File                            | Responsibility                            |
| ------------------------------- | ----------------------------------------- |
| `app.py`                        | Flask application and HTTP routes         |
| `src/config.py`                 | Application and environment configuration |
| `src/data/loader.py`            | Dataset loading and preprocessing         |
| `src/models/recommender.py`     | Movie recommendation algorithms           |
| `src/models/train_sentiment.py` | Sentiment model training                  |
| `src/models/sentiment.py`       | Sentiment model inference                 |
| `src/services/tmdb_client.py`   | TMDB API integration                      |
| `src/services/imdb_scraper.py`  | IMDb review retrieval                     |
| `src/utils/text_processing.py`  | Text and metadata utilities               |
| `scripts/train_models.py`       | Model training workflow                   |
| `scripts/verify_pipeline.py`    | Pipeline verification                     |

---

## 08. Dataset Information

The project uses three principal datasets.

| Dataset         | Description                                              |           Records |
| --------------- | -------------------------------------------------------- | ----------------: |
| `main_data.csv` | Movie titles, directors, cast, genres, combined features |             6,010 |
| `movies.csv`    | TMDB 5000 movie metadata                                 |             4,803 |
| `reviews.txt`   | Movie review text and sentiment labels                   | 6,918 parsed rows |

### Dataset Processing

The data-loading and preparation pipeline includes:

- Loading raw CSV and text datasets.
- Handling missing values.
- Normalizing movie titles.
- Removing duplicate reviews.
- Parsing movie metadata.
- Preparing combined text features.
- Converting review text into numerical features.

After duplicate removal, the sentiment dataset contains **1,291 unique reviews**.

### Dataset References

- [TMDB](https://www.themoviedb.org/)
- [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

Dataset ownership and redistribution rights remain subject to their respective terms and licenses.

---

## 09. Model Evaluation

The sentiment classifiers are evaluated using four standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score

### Experimental Results

| Model                     |   Accuracy | Precision | Recall |   F1-score |
| ------------------------- | ---------: | --------: | -----: | ---------: |
| **Logistic Regression**   | **97.30%** |    96.05% | 99.32% | **97.66%** |
| Support Vector Classifier |     96.53% |    94.81% | 99.32% |     97.01% |
| Random Forest             |     96.14% |    95.97% | 97.28% |     96.62% |
| Multinomial Naive Bayes   |     93.82% |    90.68% | 99.32% |     94.81% |

### Best Model: Logistic Regression

Logistic Regression achieved the highest F1-score among the evaluated classifiers and was selected by the training pipeline.

### Evaluation Dataset

| Dataset split        | Samples |
| -------------------- | ------: |
| Total unique reviews |   1,291 |
| Training set         |   1,032 |
| Testing set          |     259 |

Class distribution:

| Sentiment | Samples |
| --------- | ------: |
| Positive  |     732 |
| Negative  |     559 |

### Interpreting the Results

The reported results are based on a single 80/20 train-test split of a relatively small review dataset.

They demonstrate performance on this particular experimental split, not guaranteed performance on arbitrary real-world movie reviews.

Further validation using stratified cross-validation, independent review datasets, and probability calibration would strengthen the reliability of these results.

---

## 10. Installation and Setup

Follow the instructions below to run the project locally.

### Prerequisites

- Python 3.12
- Git
- pip
- A TMDB API key for external movie metadata retrieval

### Step 1: Clone the Repository

```bash
git clone https://github.com/turbodeva64-spec/End-to-End-Movie-Recommendation-Systemm.git

cd End-to-End-Movie-Recommendation-Systemm
```

### Step 2: Create a Virtual Environment

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux / macOS**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

For development dependencies:

```bash
pip install -r requirements-dev.txt
```

### Step 4: Configure Environment Variables

Copy the example configuration:

```bash
cp .env.example .env
```

On Windows, create `.env` manually if the `cp` command is unavailable.

Add the following configuration:

```env
TMDB_API_KEY=your_tmdb_api_key

FLASK_HOST=127.0.0.1
PORT=5000
FLASK_DEBUG=True

REQUEST_TIMEOUT=10
```

Obtain an API key from [The Movie Database](https://www.themoviedb.org/).

**Security:** Never commit your actual `.env` file or publish private API credentials.

### Step 5: Run the Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

The Flask application should now be accessible locally.

---

## 11. Model Training and Pipeline Verification

The repository contains scripts for training and verifying the ML pipeline.

### Train Models

```bash
python scripts/train_models.py
```

The sentiment training implementation is located in:

```text
src/models/train_sentiment.py
```

The training pipeline compares multiple classifiers, selects the best-performing model, and saves the serialized artifacts.

### Verify the Pipeline

```bash
python scripts/verify_pipeline.py
```

**Note:** Running the training workflow may replace existing model artifacts. Preserve backups if you need to retain the currently supplied models.

---

## 12. API Reference

The Flask application exposes the following routes:

| Endpoint            | Method | Description                 |
| ------------------- | ------ | --------------------------- |
| `/`                 | GET    | Application entry point     |
| `/home`             | GET    | Home page                   |
| `/health`           | GET    | Health check                |
| `/similarity`       | POST   | Movie similarity operation  |
| `/api/movie-bundle` | POST   | Movie information retrieval |
| `/recommend`        | POST   | Recommendation request      |
| `/api/sentiment`    | POST   | Sentiment prediction        |

The frontend communicates with these routes through JavaScript requests.

For the exact request parameters, response formats, and validation rules, refer to the route implementations in `app.py` and the frontend JavaScript files.

---

## 13. Testing

Automated tests are included using Pytest.

Run all tests:

```bash
pytest
```

Run with verbose output:

```bash
pytest -v
```

Run an individual test module:

```bash
pytest tests/test_recommender.py -v
```

### Test Coverage Areas

- Flask application routes.
- Dataset loading and preprocessing.
- Recommendation functionality.
- Sentiment classification.
- External service integrations.

---

## 14. Engineering Considerations and Limitations

A machine-learning application should be evaluated not only by its reported metrics but also by its data quality, operational reliability, and ability to generalize.

The current implementation has several limitations worth acknowledging:

**1. Content-based recommendations**

The primary recommendation engine relies on movie metadata. It does not learn user preferences from watch history, ratings, or collaborative interaction data.

**2. Dataset size**

The sentiment classifier uses 1,291 unique reviews after duplicate removal. A larger and more diverse dataset would improve the evaluation of generalization.

**3. Evaluation methodology**

The reported classification metrics come from a single train-test split. Cross-validation and external testing have not been established.

**4. Metadata quality**

Recommendation quality depends on the availability and completeness of movie metadata.

**5. External dependencies**

TMDB access depends on API availability and credentials. IMDb scraping can be affected by website changes, request restrictions, and access limitations.

**6. Ambiguous movie titles**

Movies with identical titles may need additional identifiers, such as release year or TMDB ID, to ensure accurate selection.

These are areas for further engineering work rather than capabilities that should be assumed to be solved.

---

## 15. Future Development Roadmap

The following improvements could extend the application beyond its current content-based architecture.

| Priority | Improvement                  | Expected Benefit                                      |
| -------- | ---------------------------- | ----------------------------------------------------- |
| High     | Hybrid recommendation engine | Combine content similarity with collaborative signals |
| High     | Larger sentiment dataset     | Improve model robustness                              |
| High     | Cross-validation             | More reliable performance estimation                  |
| High     | TMDB ID-based matching       | Resolve ambiguous movie titles                        |
| Medium   | User accounts and watchlists | Support persistent preferences                        |
| Medium   | Personalized recommendations | Adapt suggestions to user behavior                    |
| Medium   | Advanced NLP models          | Explore contextual sentiment understanding            |
| Medium   | API documentation            | Improve developer usability                           |
| Medium   | CI/CD automation             | Automate quality checks                               |
| Future   | Production deployment        | Improve availability and scalability                  |

---

## 16. Contributing

Contributions and suggestions are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.

```bash
git checkout -b feature/your-feature-name
```

3. Implement your changes.
4. Run the tests.

```bash
pytest -v
```

5. Commit your changes.

```bash
git commit -m "Add: describe your feature"
```

6. Push the branch.

```bash
git push origin feature/your-feature-name
```

7. Open a Pull Request.

---

## 17. License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.

See the [LICENSE](LICENSE) file for complete terms and conditions.

---

## 18. Acknowledgements

- [The Movie Database (TMDB)](https://www.themoviedb.org/) for movie metadata services.
- [Scikit-learn](https://scikit-learn.org/) for machine-learning tools.
- [Flask](https://flask.palletsprojects.com/) for the web application framework.
- The creators and maintainers of the datasets used in this project.

---

## About the Project

**MovieMind — End-to-End Movie Recommendation System**

A practical implementation of machine learning, natural language processing, and full-stack application development.

**Repository:** [GitHub — End-to-End Movie Recommendation System](https://github.com/turbodeva64-spec/End-to-End-Movie-Recommendation-Systemm)

\<p align="center">
&#x20; \<strong>Built with Python · Machine Learning · NLP · Flask\</strong>
\</p>

\<p align="center">
&#x20; ⭐ If you find this project useful, consider starring the repository.
\</p>
