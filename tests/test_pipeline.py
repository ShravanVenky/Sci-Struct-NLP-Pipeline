"""Regression tests for the local SciStruct demo pipeline."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scistruct.evaluate import evaluate_predictions
from scistruct.ingestion import chunk_text, clean_title, slugify
from scistruct.pipeline import DEFAULT_DATA_PATH, load_paper_examples, structure_paper


class PipelineRegressionTests(unittest.TestCase):
    """Keep the sample demo stable enough for a reviewer to run."""

    def test_sample_predictions_match_expected_metrics(self) -> None:
        examples = load_paper_examples(DEFAULT_DATA_PATH)
        predictions = [structure_paper(example).to_dict() for example in examples]

        summary = evaluate_predictions(examples, predictions)

        self.assertEqual(
            summary["aggregate"],
            {
                "method_overlap": 1.0,
                "dataset_overlap": 1.0,
                "paper_type_accuracy": 1.0,
                "average_field_coverage": 1.0,
            },
        )

    def test_chunk_text_uses_overlap_without_empty_chunks(self) -> None:
        text = " ".join(f"Sentence {index}." for index in range(150))

        chunks = chunk_text(text, max_chars=220, overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.strip() for chunk in chunks))
        self.assertIn("Sentence 0.", chunks[0])
        self.assertIn("Sentence 149.", chunks[-1])

    def test_filename_and_title_cleanup_are_stable(self) -> None:
        self.assertEqual(slugify("Structured Info Extraction v1.pdf"), "structured_info_extraction_v1_pdf")
        self.assertEqual(clean_title("Title: Structured information extraction"), "Structured information extraction")
        self.assertEqual(clean_title("https://doi.org/10.1234/example"), "")


if __name__ == "__main__":
    unittest.main()
