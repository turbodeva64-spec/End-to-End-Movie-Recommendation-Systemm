"""Tests for dataset loading, cleaning, and text processing utilities."""

from __future__ import annotations

from src.data.loader import load_main_data, load_movies_metadata, load_reviews_dataset
from src.utils.text_processing import format_runtime, normalize_title, parse_json_list


def test_normalize_title_strips_nbsp_and_whitespace() -> None:
    assert normalize_title("Hannibal\xa0           ") == "hannibal"
    assert normalize_title("  The   Dark   Knight  ") == "the dark knight"
    assert normalize_title(None) == ""


def test_parse_json_list_handles_valid_and_empty_inputs() -> None:
    assert parse_json_list('["Avatar", "Aliens"]') == ["Avatar", "Aliens"]
    assert parse_json_list("[1, 2, 3]") == [1, 2, 3]
    assert parse_json_list("[]") == []
    assert parse_json_list(None) == []


def test_format_runtime() -> None:
    assert format_runtime(120) == "2 hour(s)"
    assert format_runtime(162) == "2 hour(s) 42 min(s)"
    assert format_runtime(45) == "45 min(s)"
    assert format_runtime(0) == "N/A"
    assert format_runtime(None) == "N/A"


def test_load_main_data_cleans_nbsp_titles() -> None:
    df = load_main_data()
    assert len(df) == 6010
    assert not df["movie_title"].str.contains("\xa0").any()
    assert "hannibal" in set(df["movie_title"])
    assert "daredevil" in set(df["movie_title"])


def test_load_movies_metadata() -> None:
    df = load_movies_metadata()
    assert len(df) == 4803
    assert "normalized_title" in df.columns


def test_load_reviews_dataset_deduplicates_by_default() -> None:
    raw = load_reviews_dataset(deduplicate=False)
    dedup = load_reviews_dataset(deduplicate=True)
    assert len(raw) > len(dedup)
    assert len(dedup) == 1291
    assert set(dedup["Reviews"].unique()) == {0, 1}
