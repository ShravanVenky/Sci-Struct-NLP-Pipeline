# SciStruct: Structured Knowledge Extraction from Scientific Papers

A lightweight NLP pipeline that converts unstructured scientific papers into structured, machine-readable knowledge representations (methods, datasets, results, limitations) with embedding-based semantic retrieval.

## What This Does

- Ingests real scientific papers (`.pdf` / `.txt`)
- Extracts structured fields: methods, datasets, claims, results, limitations
- Classifies paper type (`empirical`, `survey`, `benchmark`, etc.)
- Generates embedding-ready summaries
- Supports semantic search over extracted knowledge

Use `python scripts/preview_outputs.py` after processing real papers to print a concise console preview.

## Why This Matters

Scientific knowledge is still locked inside narrative paper text: methods, datasets, claims, results, and limitations are usually easy for humans to read but hard for downstream systems to use. SciStruct demonstrates the backbone of a real scientific-paper understanding pipeline: typed extraction, retrieval-ready summaries, evaluation, and backend compatibility with future LLM or agentic AI systems.

## Architecture

```text
sample_papers.json
      |
      v
+-------------------+      +-------------------+
| paper classifier  |      | heuristic extractor|
| keyword scoring   |      | methods/datasets   |
+-------------------+      | claims/results     |
      |                    +-------------------+
      +----------+-----------------+
                 v
        schema-first JSON output
                 |
                 v
        embedding_ready_summary
                 |
                 v
        TF-IDF vector index
                 |
                 v
        semantic search demo
                 |
                 v
        evaluation_summary.json
```

## Features

- Schema-first structured knowledge extraction for scientific abstracts.
- Offline extraction of methods, datasets, key claims, results, and limitations.
- Lightweight paper type classifier for `empirical`, `theoretical`, `survey`, `methods`, and `benchmark` papers.
- TF-IDF embedding backend with cosine-similarity semantic search.
- Evaluation script for method overlap, dataset overlap, paper type accuracy, and field coverage.
- Optional `llm_extraction_prompt(text)` hook for LLM-assisted extraction or agentic AI backends.
- Local-first design: no API key, GPU, database, or external service required.

## Repository Layout

```text
SciStruct/
  data/sample_papers.json
  data/real_papers/
  outputs/example_output.json
  assets/
  scripts/ingest_paper.py
  scripts/run_real_papers.py
  scripts/run_demo.py
  src/scistruct/
    schema.py
    ingestion.py
    extractor.py
    classifier.py
    embeddings.py
    pipeline.py
    evaluate.py
```

## How To Run

```bash
pip install -r requirements.txt
python scripts/run_demo.py
```

The demo runs in under a few seconds on a normal laptop. It writes structured outputs and evaluation metrics to the `outputs/` directory.

## Testing

```bash
python -m unittest discover -s tests
```

The tests exercise the sample extraction pipeline, evaluation metrics, text chunking, and basic ingestion cleanup.

## Running On Real Papers

Place text-based PDFs or plain-text paper files in:

```text
data/real_papers/
```

The repository keeps a `.gitkeep` placeholder in this folder, but local PDFs and TXT files are ignored so large paper files are not pushed accidentally.

Run SciStruct on one paper:

```bash
python scripts/ingest_paper.py path/to/paper.pdf
```

This prints structured JSON and writes:

```text
outputs/real_paper_output.json
```

Run SciStruct on every `.pdf` and `.txt` file in `data/real_papers/`:

```bash
python scripts/run_real_papers.py
```

Folder processing writes:

```text
outputs/example_output.json
```

Text-based PDFs work best because SciStruct uses `pypdf` for lightweight text extraction. Scanned PDFs may return little or no text; in that case the script prints a clear OCR warning, but OCR is intentionally left as future work.

## Example Output on Real Scientific Papers

SciStruct was tested on real scientific literature in scientific NLP and LLM-based information extraction. The system extracts structured fields such as methods, datasets, key claims, results, and limitations, then converts them into embedding-ready summaries for downstream retrieval.

Example extracted signals:
- Methods: SciBERT, large language models, named entity recognition, relation extraction, in-context learning
- Datasets/sources: SciNLP, SciERC, arXiv, ACL Anthology, MOF
- Outputs: paper type classification, structured JSON records, semantic search index, concise summaries

This demonstrates how unstructured scientific papers can be converted into machine-readable knowledge representations for agentic AI systems.

## Relevance to Scientific NLP / Research Engineering

This project is designed as a lightweight prototype for scientific knowledge extraction at scale. It combines document ingestion, schema-first extraction, classifier logic, embeddings, and retrieval into a single end-to-end Python pipeline.

The system is intentionally modular so that heuristic components can later be replaced with:
- LLM function-calling extraction
- layout-aware PDF parsing
- OCR for scanned documents
- fine-tuned scientific NLP classifiers
- human-in-the-loop validation
- citation graph construction

## Example Output

```text
paper_id: s41467_024_45563_x
title: Structured information extraction from scientific text with large language models
methods: large language models (LLMs), MatBERT, named entity recognition
datasets: MatBERT, MOF
top claim: A joint named entity recognition and relation extraction approach can structure scientific text with large language models.
summary: This paper is classified as empirical. It uses large language models (LLMs), MatBERT, and named entity recognition to extract a simple approach to joint named entity recognition and relation extraction. It evaluates on MatBERT and MOF.
```

## Evaluation Summary

SciStruct evaluates extracted fields against expected annotations in `data/sample_papers.json`.

Metrics:

- `method_overlap`: recall-style fuzzy overlap between expected and extracted methods.
- `dataset_overlap`: recall-style fuzzy overlap between expected and extracted datasets.
- `paper_type_accuracy`: exact match against expected paper type.
- `average_field_coverage`: fraction of schema fields populated per paper.

Current demo metrics:

```json
{
  "method_overlap": 1.0,
  "dataset_overlap": 1.0,
  "paper_type_accuracy": 1.0,
  "average_field_coverage": 1.0
}
```

The current demo is intentionally small, but it exercises the core behavior expected in a larger scientific NLP pipeline: extraction, normalization, classification, indexing, and evaluation.

## Mapping To Real Scientific-Paper Knowledge Extraction

SciStruct mirrors production research workflows while staying lightweight:

- The schema is explicit before extraction, which makes outputs easier to validate and compare.
- The extractor is transparent and deterministic, which is useful for bootstrapping labels and debugging.
- The embedding-ready summary is designed to be swapped into stronger vector backends later.
- The classifier is simple by design, but its interface can be replaced by a supervised model.
- The LLM prompt hook supports refinement loops, agentic extraction, and human review without making the offline demo dependent on external APIs.

## Future Work

- PDF parsing and OCR.
- Layout-aware extraction from full papers.
- LLM agent refinement loop with provenance checks.
- Citation graph construction.
- Human-in-the-loop validation interface.
- Domain-specific fine-tuned classifiers.
