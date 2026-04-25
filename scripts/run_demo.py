"""Run the SciStruct local demo pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scistruct.evaluate import DEFAULT_EVALUATION_PATH, evaluate_file
from scistruct.pipeline import DEFAULT_QUERIES, run_pipeline


def main() -> None:
    """Run the pipeline, evaluate it, and print an internship-ready demo."""
    result = run_pipeline(queries=DEFAULT_QUERIES)
    evaluation = evaluate_file()

    print("\nSciStruct Demo: Structured Knowledge Extraction\n")
    print_summary_table(result.structured_papers)

    print("\nExtracted JSON Example\n")
    print(json.dumps(result.structured_papers[1], indent=2))

    print("\nSemantic Search Results\n")
    for query, hits in result.semantic_searches.items():
        print(f"Query: {query}")
        for hit in hits:
            print(
                f"  {hit['rank']}. {hit['paper_id']} | {hit['score']:.3f} | "
                f"{hit['paper_type']} | {hit['title']}"
            )
        print()

    print("Evaluation Summary")
    aggregate = evaluation["aggregate"]
    for metric, value in aggregate.items():
        print(f"  {metric}: {value}")

    print("\nGenerated Outputs")
    print(f"  structured outputs: {result.structured_output_path}")
    print(f"  evaluation summary: {DEFAULT_EVALUATION_PATH}")


def print_summary_table(papers: list[dict[str, Any]]) -> None:
    """Print a compact table of extracted paper-level metadata."""
    headers = ("paper_id", "paper_type", "confidence", "methods", "datasets", "title")
    rows = [
        (
            paper["paper_id"],
            paper["paper_type"],
            f"{paper['confidence']:.3f}",
            str(len(paper["methods"])),
            str(len(paper["datasets"])),
            shorten(paper["title"], 54),
        )
        for paper in papers
    ]
    widths = [
        max(len(str(row[index])) for row in [headers, *rows])
        for index in range(len(headers))
    ]
    print(format_row(headers, widths))
    print(format_row(tuple("-" * width for width in widths), widths))
    for row in rows:
        print(format_row(row, widths))


def format_row(row: tuple[str, ...], widths: list[int]) -> str:
    return " | ".join(value.ljust(width) for value, width in zip(row, widths))


def shorten(value: str, width: int) -> str:
    return value if len(value) <= width else value[: width - 3] + "..."


if __name__ == "__main__":
    main()
