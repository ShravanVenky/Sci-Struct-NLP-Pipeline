"""Simple evaluation utilities for SciStruct structured extraction."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_papers.json"
DEFAULT_STRUCTURED_PATH = PROJECT_ROOT / "outputs" / "structured_outputs.json"
DEFAULT_EVALUATION_PATH = PROJECT_ROOT / "outputs" / "evaluation_summary.json"


def evaluate_file(
    data_path: Path = DEFAULT_DATA_PATH,
    structured_path: Path = DEFAULT_STRUCTURED_PATH,
    output_path: Path = DEFAULT_EVALUATION_PATH,
) -> dict[str, Any]:
    """Evaluate structured outputs against the expected sample annotations."""
    with data_path.open("r", encoding="utf-8") as file:
        examples = json.load(file)
    with structured_path.open("r", encoding="utf-8") as file:
        predictions = json.load(file)

    summary = evaluate_predictions(examples, predictions)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    return summary


def evaluate_predictions(
    examples: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute lightweight overlap, accuracy, and coverage metrics."""
    predictions_by_id = {prediction["paper_id"]: prediction for prediction in predictions}
    per_paper: list[dict[str, Any]] = []

    for example in examples:
        expected = example["expected"]
        prediction = predictions_by_id[example["paper_id"]]
        method_overlap = list_overlap(expected["methods"], prediction.get("methods", []))
        dataset_overlap = list_overlap(expected["datasets"], prediction.get("datasets", []))
        paper_type_match = expected["paper_type"] == prediction.get("paper_type")
        coverage = field_coverage(
            prediction,
            fields=("methods", "datasets", "key_claims", "results", "limitations"),
        )
        per_paper.append(
            {
                "paper_id": example["paper_id"],
                "method_overlap": round(method_overlap, 3),
                "dataset_overlap": round(dataset_overlap, 3),
                "paper_type_match": paper_type_match,
                "field_coverage": round(coverage, 3),
            }
        )

    count = len(per_paper)
    aggregate = {
        "method_overlap": round(sum(row["method_overlap"] for row in per_paper) / count, 3),
        "dataset_overlap": round(sum(row["dataset_overlap"] for row in per_paper) / count, 3),
        "paper_type_accuracy": round(
            sum(1 for row in per_paper if row["paper_type_match"]) / count,
            3,
        ),
        "average_field_coverage": round(
            sum(row["field_coverage"] for row in per_paper) / count,
            3,
        ),
    }
    return {"aggregate": aggregate, "per_paper": per_paper}


def list_overlap(expected: Iterable[str], predicted: Iterable[str]) -> float:
    """Compute recall-style fuzzy overlap for extracted list fields."""
    expected_items = list(expected)
    predicted_items = list(predicted)
    if not expected_items:
        return 1.0 if not predicted_items else 0.0

    matched = 0
    for expected_item in expected_items:
        if any(items_match(expected_item, predicted_item) for predicted_item in predicted_items):
            matched += 1
    return matched / len(expected_items)


def items_match(left: str, right: str) -> bool:
    """Return true when two phrases overlap strongly enough to count as a match."""
    left_norm = normalize_for_match(left)
    right_norm = normalize_for_match(right)
    if not left_norm or not right_norm:
        return False
    if left_norm in right_norm or right_norm in left_norm:
        return True
    left_tokens = set(left_norm.split())
    right_tokens = set(right_norm.split())
    overlap = left_tokens & right_tokens
    return len(overlap) / max(1, len(left_tokens)) >= 0.6


def normalize_for_match(value: str) -> str:
    """Normalize text for fuzzy metric comparisons."""
    value = value.casefold()
    value = re.sub(r"[^a-z0-9.\-\s]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def field_coverage(prediction: dict[str, Any], fields: tuple[str, ...]) -> float:
    """Compute the fraction of expected fields populated in a prediction."""
    populated = sum(1 for field in fields if prediction.get(field))
    return populated / len(fields)


if __name__ == "__main__":
    evaluate_file()
