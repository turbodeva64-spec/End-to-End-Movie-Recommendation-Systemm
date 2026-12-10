"""Resilient IMDb user review scraper."""

from __future__ import annotations

import re
import bs4
import requests

from src.config import REQUEST_TIMEOUT


IMDB_ID_PATTERN = re.compile(r"^tt\d+$")
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def scrape_imdb_reviews(
    imdb_id: str | None,
    max_reviews: int = 20,
    timeout: float = REQUEST_TIMEOUT,
) -> tuple[list[str], str]:
    """Fetch user review texts from an IMDb title reviews page.

    Returns a tuple of ``(reviews, status)`` where ``status`` is one of
    ``"ok"``, ``"no_reviews"``, ``"invalid_imdb_id"``, ``"http_error"``,
    or ``"network_error"``. Never raises network/HTML parsing exceptions.
    """
    cleaned_id = (imdb_id or "").strip()
    if not IMDB_ID_PATTERN.match(cleaned_id):
        return [], "invalid_imdb_id"

    url = f"https://www.imdb.com/title/{cleaned_id}/reviews/?ref_=tt_ov_rt"
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return [], "http_error"
    except requests.RequestException:
        return [], "network_error"

    try:
        soup = bs4.BeautifulSoup(resp.text, "lxml")
    except bs4.FeatureNotFound:
        soup = bs4.BeautifulSoup(resp.text, "html.parser")

    selectors = [
        ("div", {"class": "text show-more__control"}),
        ("div", {"class": "ipc-html-content-inner-div"}),
        ("div", {"data-testid": "review-card-content"}),
    ]

    extracted: list[str] = []
    seen: set[str] = set()
    for tag, attrs in selectors:
        nodes = soup.find_all(tag, attrs)
        for node in nodes:
            text = node.get_text(" ", strip=True)
            if text and text not in seen:
                seen.add(text)
                extracted.append(text)
                if len(extracted) >= max_reviews:
                    return extracted, "ok"

    return (extracted, "ok") if extracted else ([], "no_reviews")
