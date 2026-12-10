"""Loaders and cleaners for movie recommendation and sentiment datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.config import MAIN_DATA_PATH, MOVIES_DATA_PATH, REVIEWS_DATA_PATH
from src.utils.text_processing import normalize_title


def load_main_data(path: Path = MAIN_DATA_PATH) -> pd.DataFrame:
    """Load and clean the primary movie recommendation dataset (``main_data.csv``).

    Cleans trailing non-breaking spaces (``\\xa0``) and whitespace present in
    106 raw titles so lookups match user and TMDB queries reliably.
    """
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Primary movie dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    required = {"director_name", "actor_1_name", "actor_2_name", "actor_3_name", "genres", "movie_title", "comb"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"main_data.csv is missing required columns: {sorted(missing)}")

    for col in required:
        df[col] = df[col].fillna("").astype(str)

    df["movie_title"] = df["movie_title"].map(normalize_title)
    df["comb"] = df["comb"].str.replace("\xa0", " ", regex=False).str.strip()
    df = df[df["movie_title"] != ""].reset_index(drop=True)
    return df


def load_movies_metadata(path: Path = MOVIES_DATA_PATH) -> pd.DataFrame:
    """Load the TMDB 5000 metadata dataset (``movies.csv``)."""
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"TMDB metadata dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    text_features = ["genres", "keywords", "tagline", "cast", "director", "overview", "title", "original_title"]
    for col in text_features:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    if "title" in df.columns:
        df["normalized_title"] = df["title"].map(normalize_title)
    if "original_title" in df.columns:
        df["normalized_original_title"] = df["original_title"].map(normalize_title)
    return df.reset_index(drop=True)


def load_reviews_dataset(
    path: Path = REVIEWS_DATA_PATH,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Load the labeled sentiment dataset (``reviews.txt``).

    Args:
        path: Path to tab-separated ``reviews.txt`` (label ``\\t`` comment).
        deduplicate: Whether to drop exact duplicate ``(Reviews, Comments)``
            rows. Defaults to ``True`` because the raw file contains 5,627
            exact duplicate rows out of 6,918 parsed entries.
    """
    txt_path = Path(path)
    if not txt_path.exists():
        raise FileNotFoundError(f"Sentiment reviews dataset not found: {txt_path}")

    df = pd.read_csv(txt_path, sep="\t", names=["Reviews", "Comments"])
    df["Comments"] = df["Comments"].fillna("").astype(str).str.strip()
    df = df[df["Comments"] != ""].copy()
    df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")
    df = df.dropna(subset=["Reviews"]).copy()
    df["Reviews"] = df["Reviews"].astype(int)

    if deduplicate:
        df = df.drop_duplicates(subset=["Comments"]).reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)
    return df
