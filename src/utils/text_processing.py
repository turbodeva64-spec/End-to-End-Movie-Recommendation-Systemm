"""Text normalization, JSON list parsing, and formatting utilities."""

from __future__ import annotations

import json
import re
from typing import Any


def normalize_title(title: str | None) -> str:
    """Normalize a movie title by replacing non-breaking spaces, collapsing whitespace, and lowercasing."""
    if not title:
        return ""
    cleaned = str(title).replace("\xa0", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().lower()
    return cleaned


def parse_json_list(raw: Any) -> list[Any]:
    """Safely parse a JSON-encoded list or return a list directly.

    Replaces the brittle string-splitting ``convert_to_list`` helper from the
    original codebase while preserving graceful handling of malformed input.
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    text = str(raw).strip()
    if not text or text == "[]":
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        return [parsed]
    except json.JSONDecodeError:
        stripped = text.strip("[]")
        if not stripped:
            return []
        return [item.strip().strip('"').strip("'") for item in stripped.split(",") if item.strip()]


def format_runtime(runtime_minutes: int | float | str | None) -> str:
    """Format runtime in minutes into a human-readable hours and minutes string."""
    if runtime_minutes is None or runtime_minutes == "":
        return "N/A"
    try:
        minutes = int(float(runtime_minutes))
    except (TypeError, ValueError):
        return "N/A"
    if minutes <= 0:
        return "N/A"
    hours, mins = divmod(minutes, 60)
    if hours and mins:
        return f"{hours} hour(s) {mins} min(s)"
    if hours:
        return f"{hours} hour(s)"
    return f"{mins} min(s)"
