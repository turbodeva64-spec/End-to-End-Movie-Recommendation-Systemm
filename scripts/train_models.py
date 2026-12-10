"""CLI entrypoint to train and persist the leak-free sentiment classifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.train_sentiment import train_and_evaluate


def main() -> None:
    report = train_and_evaluate()
    print("Sentiment model training complete.")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
