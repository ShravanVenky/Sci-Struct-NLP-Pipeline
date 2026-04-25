"""End-to-end SciStruct pipeline orchestration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from scistruct.classifier import classify_paper_type
from scistruct.embeddings import build_vector_index, search_similar
from scistruct.extractor import (
    ExtractionResult,
    clean_extracted_items,
    count_suspicious_items,
    extract_structured_fields,
)
from scistruct.ingestion import chunk_text
from scistruct.schema import StructuredPaper, normalize_list


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "sample_papers.json"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_QUERIES = (
    "papers using graph neural networks",
    "scientific document parsing",
    "physics reconstruction with machine learning",
)
REAL_PAPER_QUERIES = (
    "methods used in this paper",
    "datasets and experiments",
    "limitations and future work",
    "scientific claims and results",
)


@dataclass(slots=True)
class PipelineResult:
    """Runtime artifacts returned by the full pipeline."""

    structured_papers: list[dict[str, Any]]
    semantic_searches: dict[str, list[dict[str, Any]]]
    structured_output_path: Path


@dataclass(slots=True)
class RealPaperStructureResult:
    """Structured paper plus an extraction quality report entry."""

    structured_paper: StructuredPaper
    quality_report: dict[str, Any]


def load_paper_examples(path: Path = DEFAULT_DATA_PATH) -> list[dict[str, Any]]:
    """Load local scientific-paper examples."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def run_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    queries: tuple[str, ...] = DEFAULT_QUERIES,
) -> PipelineResult:
    """Run classification, extraction, JSON serialization, and semantic search."""
    papers = load_paper_examples(data_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    structured_papers = [structure_paper(paper).to_dict() for paper in papers]
    structured_output_path = output_dir / "structured_outputs.json"
    with structured_output_path.open("w", encoding="utf-8") as file:
        json.dump(structured_papers, file, indent=2)

    index = build_vector_index(structured_papers)
    semantic_searches = {
        query: search_similar(query, index, top_k=3)
        for query in queries
    }

    return PipelineResult(
        structured_papers=structured_papers,
        semantic_searches=semantic_searches,
        structured_output_path=structured_output_path,
    )


def structure_paper(paper: dict[str, Any]) -> StructuredPaper:
    """Convert one raw paper example into the structured SciStruct schema."""
    text = f"{paper['title']}. {paper['abstract']}"
    classification = classify_paper_type(text)
    extraction = extract_structured_fields(paper["abstract"])
    confidence = (classification.confidence + extraction.confidence) / 2

    return StructuredPaper(
        paper_id=paper["paper_id"],
        title=paper["title"],
        paper_type=classification.label,
        methods=extraction.methods,
        datasets=extraction.datasets,
        key_claims=extraction.key_claims,
        results=extraction.results,
        limitations=extraction.limitations,
        embedding_ready_summary=build_embedding_ready_summary(
            title=paper["title"],
            paper_type=classification.label,
            methods=extraction.methods,
            datasets=extraction.datasets,
            key_claims=extraction.key_claims,
            results=extraction.results,
            limitations=extraction.limitations,
        ),
        confidence=confidence,
    )


def structure_real_paper(
    paper: dict[str, Any],
    max_chars: int = 6000,
    overlap: int = 500,
) -> StructuredPaper:
    """Structure a real full-text paper with chunked extraction."""
    return structure_real_paper_with_quality(
        paper,
        max_chars=max_chars,
        overlap=overlap,
    ).structured_paper


def structure_real_paper_with_quality(
    paper: dict[str, Any],
    max_chars: int = 6000,
    overlap: int = 500,
) -> RealPaperStructureResult:
    """Structure a real full-text paper and return quality-report metadata."""
    full_text = paper.get("full_text") or paper.get("abstract") or ""
    title = paper.get("title") or paper.get("paper_id") or "Untitled paper"
    classification_text = f"{title}. {full_text[:12000]}"
    classification = classify_paper_type(classification_text)

    chunks = chunk_text(full_text, max_chars=max_chars, overlap=overlap)
    extractions = [extract_structured_fields(chunk) for chunk in chunks if chunk.strip()]
    merged, field_quality = merge_extractions_with_quality(extractions)
    extraction_confidence = (
        sum(extraction.confidence for extraction in extractions) / len(extractions)
        if extractions
        else 0.0
    )
    confidence = (classification.confidence + extraction_confidence) / 2

    structured_paper = StructuredPaper(
        paper_id=paper.get("paper_id", "paper"),
        title=title,
        paper_type=classification.label,
        methods=merged["methods"],
        datasets=merged["datasets"],
        key_claims=merged["key_claims"],
        results=merged["results"],
        limitations=merged["limitations"],
        embedding_ready_summary=build_embedding_ready_summary(
            title=title,
            paper_type=classification.label,
            methods=merged["methods"],
            datasets=merged["datasets"],
            key_claims=merged["key_claims"],
            results=merged["results"],
            limitations=merged["limitations"],
        ),
        confidence=confidence,
    )
    return RealPaperStructureResult(
        structured_paper=structured_paper,
        quality_report=build_quality_report_entry(structured_paper.to_dict(), field_quality),
    )


def merge_extractions(extractions: list[ExtractionResult]) -> dict[str, list[str]]:
    """Merge chunk-level extraction results into paper-level fields."""
    return merge_extractions_with_quality(extractions)[0]


def merge_extractions_with_quality(
    extractions: list[ExtractionResult],
) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    """Merge chunk-level fields and estimate removed/remaining noise."""
    field_specs = {
        "methods": (8, 140),
        "datasets": (8, 120),
        "key_claims": (6, 300),
        "results": (6, 300),
        "limitations": (5, 260),
    }
    raw_by_field = {
        "methods": [item for extraction in extractions for item in extraction.methods],
        "datasets": [item for extraction in extractions for item in extraction.datasets],
        "key_claims": [item for extraction in extractions for item in extraction.key_claims],
        "results": [item for extraction in extractions for item in extraction.results],
        "limitations": [item for extraction in extractions for item in extraction.limitations],
    }

    merged: dict[str, list[str]] = {}
    quality: dict[str, dict[str, int]] = {}
    for field, (max_items, max_length) in field_specs.items():
        raw_items = raw_by_field[field]
        preliminary = merge_informative_items(
            raw_items,
            max_items=max_items * 3,
            max_length=max_length,
        )
        cleaned = clean_extracted_items(preliminary, category=field, max_items=max_items)
        merged[field] = cleaned
        remaining_noise = count_suspicious_items(cleaned, field)
        removed_estimate = max(0, len(preliminary) - len(cleaned))
        noise_flags = (
            removed_estimate
            + count_suspicious_items(preliminary, field)
            + remaining_noise
        )
        quality[field] = {
            "raw_candidates": len(normalize_list(raw_items)),
            "removed_or_remaining_noise": noise_flags,
            "remaining_noise": remaining_noise,
        }
    return merged, quality


def build_quality_report_entry(
    paper: dict[str, Any],
    field_quality: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Create one output quality report entry."""
    noise_by_field = {
        field: values["removed_or_remaining_noise"]
        for field, values in field_quality.items()
    }
    return {
        "paper_id": paper["paper_id"],
        "title": paper["title"],
        "number_of_methods": len(paper.get("methods", [])),
        "number_of_datasets": len(paper.get("datasets", [])),
        "number_of_claims": len(paper.get("key_claims", [])),
        "number_of_results": len(paper.get("results", [])),
        "number_of_limitations": len(paper.get("limitations", [])),
        "estimated_noise_flags": {
            "total": sum(noise_by_field.values()),
            **noise_by_field,
        },
    }


def merge_informative_items(
    items: list[str],
    max_items: int,
    max_length: int,
) -> list[str]:
    """Deduplicate extracted strings and keep the most informative items."""
    candidates: dict[str, tuple[str, float, int]] = {}
    for order, item in enumerate(normalize_list(items)):
        cleaned = " ".join(item.split()).strip()
        if len(cleaned) < 3:
            continue
        if len(cleaned) > max_length:
            cleaned = cleaned[:max_length].rsplit(" ", 1)[0].strip(" ,;:.") + "..."
        key = _match_key(cleaned)
        score = _informativeness_score(cleaned)
        if key not in candidates or score > candidates[key][1]:
            candidates[key] = (cleaned, score, order)

    ranked = sorted(candidates.values(), key=lambda row: (-row[1], row[2]))
    return [item for item, _, _ in ranked[:max_items]]


def build_embedding_ready_summary(
    title: str,
    paper_type: str,
    methods: list[str],
    datasets: list[str],
    key_claims: list[str],
    results: list[str],
    limitations: list[str],
) -> str:
    """Create a dense text summary optimized for embedding/retrieval backends."""
    clean_methods = [_clean_summary_fragment(item) for item in methods[:3]]
    method_text = _format_short_list([item for item in clean_methods if item])
    topic_text = _shorten_text(_infer_main_topic(title, key_claims), 180)
    clean_datasets = [_clean_summary_fragment(item) for item in datasets[:4]]
    dataset_text = _format_short_list([item for item in clean_datasets if item])
    result_text = (
        _shorten_text(results[0], 210)
        if results
        else "No clear top result was extracted."
    )
    limitation_text = (
        _shorten_text(limitations[0], 180)
        if limitations
        else "No explicit limitation was extracted."
    )
    action = _summary_action(title, methods, key_claims)
    methods_or_fallback = method_text or "the extracted methodology"

    sentences = [
        f"This paper is classified as {paper_type}.",
        f"It uses {methods_or_fallback} to {action} {topic_text}",
    ]
    if dataset_text:
        sentences.append(f"It evaluates on {dataset_text}.")
    if result_text:
        sentences.append(f"Key result: {result_text}")
    if limitation_text:
        sentences.append(f"Main limitation: {limitation_text}")

    return _shorten_text(" ".join(sentences), 900)


def _join_field(name: str, values: list[str]) -> str:
    return f"{name}: {', '.join(values)}" if values else ""


def _format_short_list(values: list[str]) -> str:
    if not values:
        return ""
    if len(values) == 1:
        return values[0]
    if len(values) == 2:
        return f"{values[0]} and {values[1]}"
    return f"{', '.join(values[:-1])}, and {values[-1]}"


def _shorten_text(value: str, max_chars: int) -> str:
    text = _clean_summary_fragment(value)
    if len(text) <= max_chars:
        return _ensure_period(text)
    shortened = _truncate_at_clean_boundary(text, max_chars)
    return _ensure_period(shortened)


def _clean_summary_fragment(value: str) -> str:
    text = " ".join(str(value).split()).strip()
    text = re.sub(r"\.{2,}$", "", text).strip()
    text = re.sub(r"^limitations\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+and\s+fails$", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r",?\s+which\s+is\s+.*\bbut\s+(substantially|slightly)?\s*(lower|higher)$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip(" .,:;")


def _trim_weak_summary_end(value: str) -> str:
    weak_endings = {
        "a",
        "an",
        "and",
        "any",
        "as",
        "but",
        "for",
        "in",
        "of",
        "or",
        "than",
        "the",
        "to",
        "while",
        "with",
    }
    words = _clean_summary_fragment(value).split()
    while len(words) > 1 and words[-1].casefold().strip(".,;:") in weak_endings:
        words.pop()
    return " ".join(words)


def _truncate_at_clean_boundary(text: str, max_chars: int) -> str:
    candidate = text[:max_chars].rsplit(" ", 1)[0]
    for marks, min_fraction in (((". ", "; ", ": "), 0.55), ((", ",), 0.65)):
        boundaries = [candidate.rfind(mark) for mark in marks]
        boundary = max(boundaries)
        if boundary >= int(max_chars * min_fraction):
            return _clean_summary_fragment(candidate[: boundary + 1])
    return _trim_weak_summary_end(candidate)


def _ensure_period(value: str) -> str:
    text = _clean_summary_fragment(value)
    if not text:
        return ""
    if text[-1] in ".!?":
        return text
    return f"{text}."


def _infer_main_topic(title: str, key_claims: list[str]) -> str:
    source = key_claims[0] if key_claims else title
    topic = _clean_summary_fragment(source)
    topic = re.sub(
        r"^((here,\s+)?we|this paper|the paper)\s+"
        r"(introduce|introduces|present|presents|propose|proposes|evaluate|evaluates|"
        r"demonstrate|demonstrates|show|shows|argue|argues|find|finds)\s+(that\s+)?",
        "",
        topic,
        flags=re.IGNORECASE,
    )
    topic = re.split(r"\s+and\s+(demonstrate|publish|show|evaluate)\b", topic, maxsplit=1)[0]
    return topic or title


def _summary_action(title: str, methods: list[str], key_claims: list[str]) -> str:
    text = " ".join([title, *methods[:3], *key_claims[:1]]).casefold()
    if re.search(
        r"\b(extract|extraction|entity|entities|named entity|relation extraction|information extraction)\b",
        text,
    ):
        return "extract"
    if re.search(r"\b(structure|structured|schema|json|knowledge representation|document parsing)\b", text):
        return "structure"
    return "study"


def _match_key(value: str) -> str:
    return "".join(char for char in value.casefold() if char.isalnum() or char.isspace()).strip()


def _informativeness_score(value: str) -> float:
    score = min(len(value) / 90, 2.5)
    if any(char.isdigit() for char in value):
        score += 1.0
    if any(token in value.casefold() for token in ("dataset", "benchmark", "f1", "auc", "%", "limitation")):
        score += 0.7
    if 6 <= len(value.split()) <= 32:
        score += 0.5
    return score
