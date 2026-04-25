"""Run SciStruct over all real papers in data/real_papers."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scistruct.embeddings import build_vector_index, search_similar
from scistruct.ingestion import make_paper_record_from_file
from scistruct.pipeline import DEFAULT_OUTPUT_DIR, REAL_PAPER_QUERIES, structure_real_paper_with_quality


REAL_PAPERS_DIR = PROJECT_ROOT / "data" / "real_papers"
REAL_OUTPUT_PATH = DEFAULT_OUTPUT_DIR / "example_output.json"
QUALITY_REPORT_PATH = DEFAULT_OUTPUT_DIR / "output_quality_report.json"


def main() -> None:
    """Process every PDF/TXT file in data/real_papers and run semantic search."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    REAL_PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = find_real_paper_files(REAL_PAPERS_DIR)

    if not paths:
        with REAL_OUTPUT_PATH.open("w", encoding="utf-8") as file:
            json.dump([], file, indent=2)
        with QUALITY_REPORT_PATH.open("w", encoding="utf-8") as file:
            json.dump([], file, indent=2)
        print(
            f"No .pdf or .txt files found in {REAL_PAPERS_DIR}. "
            "Add text-based scientific PDFs or TXT files there, then rerun this script."
        )
        print(f"Wrote empty output list to {REAL_OUTPUT_PATH}")
        print(f"Wrote empty quality report to {QUALITY_REPORT_PATH}")
        return

    structured_papers: list[dict[str, Any]] = []
    quality_report: list[dict[str, Any]] = []
    for path in paths:
        try:
            record = make_paper_record_from_file(path)
            result = structure_real_paper_with_quality(record)
            structured_papers.append(result.structured_paper.to_dict())
            quality_report.append(result.quality_report)
            print(f"Processed {path.name}")
        except Exception as exc:
            print(f"Warning: skipped {path} because ingestion failed: {exc}")

    with REAL_OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(structured_papers, file, indent=2)
    with QUALITY_REPORT_PATH.open("w", encoding="utf-8") as file:
        json.dump(quality_report, file, indent=2)

    if not structured_papers:
        print(f"No papers were successfully processed. Wrote empty output list to {REAL_OUTPUT_PATH}")
        print(f"Wrote empty quality report to {QUALITY_REPORT_PATH}")
        return

    print("\nReal Paper Summary")
    for paper in structured_papers:
        print(
            f"  {paper['paper_id']} | {paper['paper_type']} | "
            f"{paper['confidence']:.3f} | {paper['title']}"
        )

    index = build_vector_index(structured_papers)
    print("\nSemantic Search Results")
    for query in REAL_PAPER_QUERIES:
        print(f"Query: {query}")
        for hit in search_similar(query, index, top_k=min(3, len(structured_papers))):
            print(
                f"  {hit['rank']}. {hit['paper_id']} | {hit['score']:.3f} | "
                f"{hit['paper_type']} | {hit['title']}"
            )
        print()

    print(f"Saved structured outputs to {REAL_OUTPUT_PATH}")
    print(f"Saved output quality report to {QUALITY_REPORT_PATH}")


def find_real_paper_files(directory: Path) -> list[Path]:
    """Return supported real-paper files sorted by filename."""
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() in {".pdf", ".txt"}
    )


if __name__ == "__main__":
    main()
