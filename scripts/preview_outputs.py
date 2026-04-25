"""Preview structured real-paper outputs in a readable console format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "example_output.json"
SEPARATOR = "-" * 40
MAX_TEXT_CHARS = 120


def main() -> None:
    """Load real-paper outputs and print a compact human-readable preview."""
    papers = load_outputs(OUTPUT_PATH)
    if not papers:
        print(f"No structured paper outputs found at {OUTPUT_PATH}.")
        print("Run: python scripts/run_real_papers.py")
        return

    for paper in papers:
        print_paper_preview(paper)


def load_outputs(path: Path) -> list[dict[str, Any]]:
    """Load structured outputs, returning an empty list when unavailable."""
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def print_paper_preview(paper: dict[str, Any]) -> None:
    """Print one paper in a concise readable format."""
    print(SEPARATOR)
    print(f"Paper ID: {truncate(get_text(paper, 'paper_id'))}")
    print(f"Title: {truncate(get_text(paper, 'title'))}")
    print(f"Type: {truncate(get_text(paper, 'paper_type'))}")
    print()

    print("Methods:")
    print_items(paper.get("methods", []), max_items=3)
    print()

    print("Datasets:")
    print_items(paper.get("datasets", []), max_items=3)
    print()

    print("Top Claim:")
    print(truncate(first_item(paper.get("key_claims", []))))
    print()

    print("Top Result:")
    print(truncate(first_item(paper.get("results", []))))
    print()

    print("Top Limitation:")
    print(truncate(first_item(paper.get("limitations", []))))
    print()

    print("Summary:")
    print(truncate(get_text(paper, "embedding_ready_summary")))
    print()
    print(SEPARATOR)
    print()


def print_items(values: Any, max_items: int) -> None:
    """Print up to max_items list entries with safe fallbacks."""
    items = values if isinstance(values, list) else []
    shown = [truncate(str(item)) for item in items[:max_items] if str(item).strip()]
    if not shown:
        print("- None found")
        return
    for item in shown:
        print(f"- {item}")


def get_text(paper: dict[str, Any], key: str) -> str:
    """Return a safely stringified field value."""
    value = paper.get(key, "")
    return str(value).strip() if value is not None else ""


def first_item(values: Any) -> str:
    """Return the first non-empty item from a list-like field."""
    if not isinstance(values, list):
        return "None found"
    for value in values:
        text = str(value).strip()
        if text:
            return text
    return "None found"


def truncate(value: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """Truncate text at a word boundary for readable previews."""
    text = " ".join(str(value).split())
    if not text:
        return "None found"
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0].rstrip(".,;:") + "..."


if __name__ == "__main__":
    main()
