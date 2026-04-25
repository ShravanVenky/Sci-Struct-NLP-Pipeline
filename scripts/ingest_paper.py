"""Ingest and structure one real scientific paper file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scistruct.ingestion import make_paper_record_from_file
from scistruct.pipeline import DEFAULT_OUTPUT_DIR, structure_real_paper


def main() -> None:
    """Run one-file ingestion and print structured JSON."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Extract structured knowledge from one PDF or TXT paper.")
    parser.add_argument("path", type=Path, help="Path to a .pdf or .txt scientific paper")
    args = parser.parse_args()

    record = make_paper_record_from_file(args.path)
    structured = structure_real_paper(record).to_dict()

    DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = DEFAULT_OUTPUT_DIR / "real_paper_output.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(structured, file, indent=2)

    print(json.dumps(structured, indent=2))
    print(f"\nSaved structured output to {output_path}")


if __name__ == "__main__":
    main()
