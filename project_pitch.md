# SciStruct Project Pitch

SciStruct is a lightweight research-engineering prototype for turning scientific papers into structured, retrieval-ready knowledge. Built an end-to-end NLP pipeline that ingests scientific papers, extracts structured knowledge including methods, datasets, results, and limitations, and enables semantic retrieval via embeddings, designed for integration into agentic AI systems.

## Resume Bullets

- Built a schema-first scientific NLP pipeline that ingests abstracts and full-text papers, classifies paper type, extracts structured fields, and serializes validated JSON outputs.
- Implemented deterministic extraction, lightweight classification, TF-IDF embeddings, and semantic search to demonstrate an end-to-end research knowledge retrieval workflow.
- Evaluated the pipeline on real scientific NLP and LLM-based information extraction papers, producing concise summaries for downstream retrieval and agentic AI use cases.

## Interview Talking Points

- SciStruct shows how unstructured research literature can become machine-readable knowledge for retrieval, review, and AI agent workflows.
- The project is intentionally local-first and reproducible, so the demo runs without paid APIs, GPUs, databases, or external services.
- The schema-first design makes outputs easier to validate, compare, and replace with stronger extraction models later.
- The classifier and extractor are transparent heuristics, which makes failure modes easier to debug before introducing LLM components.
- The embedding-ready summaries connect information extraction with downstream semantic search, making the project relevant to both NLP and production retrieval systems.

## Technical Limitations

- Heuristic extraction can miss subtle claims, nested relations, and domain-specific terminology outside the supported patterns.
- PDF parsing depends on text-based PDFs and does not yet handle scanned documents or complex layout reliably.
- The current embedding backend is TF-IDF, which is useful for local demos but less expressive than modern neural embeddings.

## Future Improvements

- Replace heuristic extraction with LLM function-calling or fine-tuned scientific NLP models.
- Add layout-aware PDF parsing, OCR, and provenance tracking from extracted fields back to source spans.
- Expand evaluation with larger annotated datasets, human-in-the-loop validation, and citation graph construction.
