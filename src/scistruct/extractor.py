"""Offline heuristic extraction for scientific-paper structured knowledge."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

from scistruct.schema import normalize_list


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Heuristic extraction result before schema assembly."""

    methods: list[str]
    datasets: list[str]
    key_claims: list[str]
    results: list[str]
    limitations: list[str]
    confidence: float


METHOD_LEXICON: tuple[str, ...] = (
    "LLM",
    "GPT",
    "GPT-3",
    "Llama",
    "Llama-2",
    "SciBERT",
    "BERT",
    "MatBERT",
    "GROBID",
    "TF-IDF",
    "LoRA",
    "named entity recognition",
    "relation extraction",
    "fine-tuning",
    "in-context learning",
    "prompt-completion",
    "prompt",
    "embedding",
    "classifier",
    "human-in-the-loop",
    "document parsing",
    "sequence-to-sequence",
    "message-passing graph neural network",
    "graph neural network",
    "attention pooling",
    "layout-aware transformer",
    "section segmentation",
    "sequence labeling",
    "constrained JSON decoding",
    "systematic literature review",
    "literature review",
    "taxonomy",
    "retrieval-augmented generation",
    "tool use",
    "self-reflection",
    "planning",
    "convolutional autoencoders",
    "particle transformers",
    "differentiable simulators",
    "contrastive pretraining",
    "latent disease factor model",
    "Rademacher complexity",
    "PAC-Bayes analysis",
    "hard-negative sampling",
    "transformer",
    "large language model",
    "vision transformer",
    "convolutional neural network",
    "random forest",
    "support vector machine",
    "logistic regression",
    "Bayesian inference",
    "Monte Carlo simulation",
    "molecular dynamics simulation",
    "finite element simulation",
    "PURE",
    "PLMarker",
    "PL-Marker",
)

DATASET_LEXICON: tuple[str, ...] = (
    "SciERC",
    "SciNLP",
    "SciIE",
    "ACL Anthology",
    "MOF",
    "MatBERT",
    "MoleculeNet",
    "QM9",
    "ESOL",
    "PubLayNet",
    "arXiv-DocSet",
    "CiteWorth",
    "LHC-Calorimeter",
    "JetClass",
    "MIMIC-CXR",
    "CheXpert",
    "arXiv",
    "PubMed",
    "ImageNet",
    "MNIST",
    "CIFAR",
    "CIFAR-10",
    "CIFAR-100",
    "SQuAD",
    "GLUE",
    "SuperGLUE",
    "MMLU",
    "MS COCO",
    "COCO",
    "WMT",
    "HumanEval",
    "GSM8K",
    "MedQA",
    "PubMedQA",
    "PhysioNet",
    "OpenML",
    "LAION",
    "Common Crawl",
    "Semantic Scholar",
)

KNOWN_SHORT_TERMS: tuple[str, ...] = (
    "GPT",
    "GPT-3",
    "Llama",
    "Llama-2",
    "large language model",
    "transformer",
    "SciERC",
    "SciNLP",
    "SciIE",
    "ACL Anthology",
    "SQuAD",
    "arXiv",
    "PubMed",
    "GROBID",
    "MOF",
    "BERT",
    "SciBERT",
    "MatBERT",
    "TF-IDF",
    "LoRA",
    "NER",
    "RE",
    "PURE",
    "PLMarker",
    "PL-Marker",
    "named entity recognition",
    "relation extraction",
    "fine-tuning",
    "in-context learning",
    "document parsing",
    "sequence-to-sequence",
    "human-in-the-loop",
    "classifier",
    "embedding",
    "QM9",
    "ESOL",
    "taxonomy",
    "attention pooling",
    "PAC-Bayes analysis",
    "Rademacher complexity",
)

JUNK_PHRASES: tuple[str, ...] = (
    "acknowledgements",
    "acknowledgments",
    "references",
    "supplementary",
    "copyright",
    "doi.org",
    "arxiv.org",
    "downloaded from",
    "all rights reserved",
    "published in",
    "corresponding author",
    "university of",
)

METHOD_KEYWORDS: tuple[str, ...] = (
    "llm",
    "large language model",
    "gpt",
    "llama",
    "transformer",
    "scibert",
    "bert",
    "matbert",
    "grobid",
    "tf-idf",
    "named entity recognition",
    "ner",
    "relation extraction",
    "fine-tun",
    "prompt",
    "in-context learning",
    "embedding",
    "classifier",
    "classification",
    "human-in-the-loop",
    "document parsing",
    "sequence-to-sequence",
    "lora",
    "graph neural network",
    "attention pooling",
    "bayesian",
    "rademacher",
    "pac-bayes",
    "autoencoder",
    "simulator",
)

DATASET_KEYWORDS: tuple[str, ...] = (
    "dataset",
    "benchmark",
    "corpus",
    "abstracts",
    "papers",
    "annotations",
    "annotated",
    "arxiv",
    "pubmed",
    "semantic scholar",
    "acl anthology",
)

CLAIM_KEYWORDS: tuple[str, ...] = (
    "we introduce",
    "we propose",
    "we present",
    "we demonstrate",
    "this paper",
    "our approach",
    "our method",
    "we show",
    "we find",
)

RESULT_KEYWORDS: tuple[str, ...] = (
    "achieves",
    "improves",
    "outperforms",
    "demonstrates",
    "evaluated",
    "f1",
    "accuracy",
    "precision",
    "recall",
    "satisfaction",
    "performance",
    "improvement",
    "benchmark",
)

LIMITATION_KEYWORDS: tuple[str, ...] = (
    "limitation",
    "limited",
    "fails",
    "failure",
    "hallucination",
    "token limit",
    "noisy",
    "costly",
    "annotation density",
    "dataset scale",
    "future work",
)

CLAIM_MARKERS: tuple[str, ...] = (
    "we propose",
    "we introduce",
    "we present",
    "we show",
    "we find",
    "we demonstrate",
    "our method",
    "we evaluate",
    "the results demonstrate",
    "results demonstrate",
    "experiments show",
    "the survey argues",
    "the theory predicts",
    "support",
    "can accelerate",
    "can amplify",
)

RESULT_MARKERS: tuple[str, ...] = (
    "achieves",
    "improves",
    "increases",
    "reduces",
    "reduce",
    "report",
    "find",
    "we find",
    "we report",
    "we observe",
    "we evaluate",
    "experiments show",
    "results demonstrate",
    "showing",
    "corroborate",
    "outperforms",
    "state-of-the-art",
    "significant",
    "performance",
    "macro-f1",
    "rmse",
    "auc",
    "auroc",
    "%",
)

LIMITATION_MARKERS: tuple[str, ...] = (
    "limitation",
    "limited by",
    "remains sensitive",
    "does not yet",
    "lack",
    "lacks",
    "assumes",
    "noisy ocr",
    "future work",
    "threats to validity",
    "failure",
    "fails",
    "cannot",
)


def clean_extracted_items(items: list[str], category: str, max_items: int = 8) -> list[str]:
    """Clean, deduplicate, and rank extracted items for professional output."""
    category = category.casefold()
    candidates: dict[str, tuple[str, float, int]] = {}

    for order, item in enumerate(items):
        cleaned = normalize_category_item(clean_item_text(item), category)
        if is_suspicious_item(cleaned, category):
            continue

        key = item_key(cleaned)
        score = category_relevance_score(cleaned, category)
        if key not in candidates or score > candidates[key][1]:
            candidates[key] = (cleaned, score, order)

    ranked = sorted(candidates.values(), key=lambda row: (-row[1], row[2]))
    ranked_items = [item for item, _, _ in ranked]
    if category in {"methods", "datasets"}:
        ranked_items = _drop_subsumed(ranked_items)
    return ranked_items[:max_items]


def count_suspicious_items(items: list[str], category: str) -> int:
    """Count items likely to be extraction noise for reporting."""
    return sum(1 for item in items if is_suspicious_item(clean_item_text(item), category))


def extract_structured_fields(text: str) -> ExtractionResult:
    """Extract methods, datasets, claims, results, and limitations offline."""
    sentences = split_sentences(text)
    methods = extract_methods(text)
    datasets = extract_datasets(text)
    results = extract_result_sentences(sentences)
    key_claims = extract_claim_sentences(sentences, results)
    limitations = extract_limitation_sentences(sentences)
    confidence = estimate_extraction_confidence(
        methods=methods,
        datasets=datasets,
        key_claims=key_claims,
        results=results,
        limitations=limitations,
    )

    return ExtractionResult(
        methods=methods,
        datasets=datasets,
        key_claims=key_claims,
        results=results,
        limitations=limitations,
        confidence=confidence,
    )


def split_sentences(text: str) -> list[str]:
    """Split an abstract into clean sentence-like units."""
    pieces = re.split(r"(?<=[.!?])\s+", text.strip())
    return [piece.strip(" .") for piece in pieces if piece.strip(" .")]


def extract_methods(text: str) -> list[str]:
    """Extract method names with a curated scientific NLP/ML lexicon."""
    normalized = text.casefold()
    methods = [method for method in METHOD_LEXICON if method.casefold() in normalized]

    if "survey" in normalized and "taxonomy" in normalized:
        methods.append("systematic literature review")

    introduced: list[str] = []
    method_patterns = (
        r"\b(?:we propose|we introduce|we present|we develop|we evaluate|we use|we apply)\s+"
        r"(?:a|an|the|our)?\s*([^.;]{5,180})",
        r"\bour method\s+(?:uses|combines|employs|is based on|builds on)\s+([^.;]{5,180})",
        r"\b(?:combines?|compare|compares|using)\s+([^.;]{5,180})",
        r"\b(?:method|approach|framework|model)\s+(?:called|named)\s+([A-Z][^.;,]{2,100})",
    )
    for pattern in method_patterns:
        introduced.extend(re.findall(pattern, text, flags=re.IGNORECASE))

    methods.extend(_split_candidate_list(phrase) for phrase in introduced)
    cleaned = _clean_phrases(_flatten(methods), max_items=12, strip_articles=True)
    return _drop_subsumed(cleaned)[:8]


def extract_datasets(text: str) -> list[str]:
    """Extract benchmark and corpus names from text."""
    datasets: list[str] = []
    for dataset in sorted(DATASET_LEXICON, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(dataset)}(?![A-Za-z0-9])", text):
            _append_dataset_candidate(datasets, dataset)
    paper_corpus_match = re.search(
        r"\b(\d+\s+papers\s+on\s+[^.]+?)(?:\s+and\s+organizes|\s+covering|[.])",
        text,
        flags=re.IGNORECASE,
    )
    if paper_corpus_match:
        _append_dataset_candidate(datasets, paper_corpus_match.group(1))
    for candidate in extract_contextual_datasets(text):
        _append_dataset_candidate(datasets, candidate)
    return normalize_list(datasets)


def extract_contextual_datasets(text: str) -> list[str]:
    """Extract dataset-like names near corpus, benchmark, and experiment language."""
    candidates: list[str] = []
    before_marker = re.findall(
        r"\b([A-Z][A-Za-z0-9_.-]*(?:\s+[A-Z][A-Za-z0-9_.-]*)?)\s+"
        r"(?:dataset|datasets|benchmark|benchmarks|corpus|corpora|simulation|simulations)\b",
        text,
    )
    candidates.extend(before_marker)

    after_marker = re.findall(
        r"\b(?:dataset|datasets|benchmark|benchmarks|corpus|corpora|simulation|simulations)\s+"
        r"(?:including|include|such as|from|:)\s+([^.;]{2,180})",
        text,
        flags=re.IGNORECASE,
    )
    for phrase in after_marker:
        candidates.extend(_split_dataset_candidates(phrase))

    evaluated_on = re.findall(
        r"\b(?:evaluated on|experiments on|trained on|tested on|benchmarked on|we evaluate on)\s+([^.;]{2,180})",
        text,
        flags=re.IGNORECASE,
    )
    for phrase in evaluated_on:
        candidates.extend(_split_dataset_candidates(phrase))

    return [candidate for candidate in candidates if _is_dataset_like(candidate)]


def extract_result_sentences(sentences: Iterable[str]) -> list[str]:
    """Return sentences that report measurements or empirical findings."""
    results: list[str] = []
    for sentence in sentences:
        normalized = sentence.casefold()
        has_marker = any(marker in normalized for marker in RESULT_MARKERS)
        has_number = bool(re.search(r"\b\d+(?:\.\d+)?\s*(?:%|points?|macro-f1|auc|auroc|rmse)?\b", normalized))
        qualitative_result = normalized.startswith(
            ("we find", "we report", "we observe", "experiments show", "results demonstrate")
        )
        if has_marker and (has_number or qualitative_result or "corroborate" in normalized):
            results.append(sentence)
    return _clean_phrases(results, max_items=5, strip_articles=False)


def extract_claim_sentences(sentences: Iterable[str], results: list[str]) -> list[str]:
    """Return concise claim sentences, avoiding exact duplicates of results."""
    result_keys = {result.casefold() for result in results}
    claims: list[str] = []
    for sentence in sentences:
        normalized = sentence.casefold()
        if normalized in result_keys:
            continue
        if any(marker in normalized for marker in CLAIM_MARKERS):
            claims.append(sentence)
    return _clean_phrases(claims, max_items=4, strip_articles=False)


def extract_limitation_sentences(sentences: Iterable[str]) -> list[str]:
    """Return limitation or failure-mode statements."""
    limitations = []
    for sentence in sentences:
        normalized = sentence.casefold()
        if not any(marker in normalized for marker in LIMITATION_MARKERS):
            continue
        if re.search(r"\b(?:overcoming|addressing|overcome|addresses its own)\s+(?:the\s+)?limitations\b", normalized):
            continue
        if normalized.startswith("to address this limitation"):
            continue
        limitations.append(sentence)
    return _clean_phrases(limitations, max_items=3, strip_articles=False)


def clean_item_text(item: str) -> str:
    """Normalize one extracted phrase or sentence."""
    text = str(item)
    text = text.replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("−", "-")
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip(" \t\n\r•*-;:,")
    text = re.sub(
        r"^\d+(?:\.\d+)*\s+"
        r"(?:introduction|related work|background|methods?|experiments?|results?|discussion|limitations?|conclusion)"
        r"\b[:.\s-]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(
        r"^\d+(?:\.\d+)*\s+"
        r"(?:evaluation settings and results|result analysis|supervised baselines|user study\s*&\s*workshop)\b[:.\s-]*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    text = re.sub(r"^(?:Table|Figure|Fig\.)\s*\d+\.?\s*", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s*\[[\d,\s-]{1,30}\]", "", text)
    text = re.sub(r"\s*\(\s*(?:[A-Z][A-Za-z-]+ et al\.,?\s*)?\d{4}[a-z]?\s*\)", "", text)
    text = re.sub(r"\s+\d+\s+\d+\s+[A-Z]$", "", text)
    text = re.sub(r"\bF\s+1\b", "F1", text)
    text = re.sub(r"\s+", " ", text).strip(" .;:,")
    return text


def normalize_category_item(item: str, category: str) -> str:
    """Collapse noisy category-specific phrases into cleaner labels."""
    if category == "methods":
        if "large language model" in item.casefold() or "llm" in item.casefold():
            return "large language models (LLMs)"
        known_methods = [
            "GROBID",
            "SciBERT",
            "MatBERT",
            "BERT",
            "GPT-3",
            "Llama-2",
            "LoRA",
            "TF-IDF",
            "named entity recognition",
            "relation extraction",
            "in-context learning",
            "human-in-the-loop",
            "sequence-to-sequence",
            "document parsing",
        ]
        lowered = item.casefold()
        for method in known_methods:
            if method.casefold() in lowered:
                return method
    if category == "datasets":
        known = _known_datasets_in_phrase(item)
        if known:
            return known[0]
    return item


def is_suspicious_item(item: str, category: str) -> bool:
    """Return true when an extracted item looks like table, citation, or PDF noise."""
    if not item:
        return True

    normalized = item.casefold()
    words = re.findall(r"[A-Za-z][A-Za-z0-9-]*", item)
    if len(words) < 4 and not is_known_short_term(item):
        return True

    if contains_blocking_junk(normalized, category):
        return True
    if looks_like_reference_fragment(item):
        return True
    if mostly_numbers(item):
        return True
    if looks_like_raw_table_dump(item):
        return True

    if category == "methods" and looks_like_bad_method(item):
        return True
    if category == "datasets" and looks_like_bad_dataset(item):
        return True
    if category == "key_claims" and looks_like_bad_claim(item):
        return True
    if category == "results" and looks_like_bad_result(item):
        return True
    if category == "limitations" and looks_like_bad_limitation(item):
        return True
    return False


def category_relevance_score(item: str, category: str) -> float:
    """Score useful items higher so final output reads like a curated summary."""
    normalized = item.casefold()
    score = min(len(item) / 110, 2.0)
    if is_known_short_term(item):
        score += 1.8
    keywords = {
        "methods": METHOD_KEYWORDS,
        "datasets": DATASET_KEYWORDS,
        "key_claims": CLAIM_KEYWORDS,
        "results": RESULT_KEYWORDS,
        "limitations": LIMITATION_KEYWORDS,
    }.get(category, ())
    score += sum(1.4 for keyword in keywords if keyword in normalized)
    if any(char.isdigit() for char in item) and category in {"results", "datasets"}:
        score += 0.5
    if 8 <= len(item.split()) <= 38:
        score += 0.6
    return score


def is_known_short_term(item: str) -> bool:
    """Allow compact scientific names that would otherwise be too short."""
    normalized = item.casefold().strip()
    for term in KNOWN_SHORT_TERMS:
        term_normalized = term.casefold()
        if term_normalized == normalized:
            return True
        if len(term_normalized) <= 3:
            if re.search(rf"(?<![a-z0-9]){re.escape(term_normalized)}(?![a-z0-9])", normalized):
                return True
        elif term_normalized in normalized:
            return True
    return False


def contains_blocking_junk(normalized: str, category: str) -> bool:
    if any(phrase in normalized for phrase in JUNK_PHRASES):
        return True
    has_visual_reference = "table" in normalized or "figure" in normalized or "fig." in normalized
    if has_visual_reference and not clearly_meaningful_table_reference(normalized, category):
        return True
    if " page " in f" {normalized} ":
        return True
    return False


def clearly_meaningful_table_reference(normalized: str, category: str) -> bool:
    """Keep readable result sentences that merely refer to a table."""
    return category == "results" and any(keyword in normalized for keyword in RESULT_KEYWORDS)


def looks_like_reference_fragment(item: str) -> bool:
    normalized = item.casefold()
    method_reference = any(word in normalized for word in METHOD_KEYWORDS)
    return (
        bool(re.match(r"^[A-Z]\.,\s*[A-Z]", item))
        or bool(re.search(r"\b[A-Z]\.,\s*[A-Z][a-z]+", item))
        or ("technical report" in normalized and re.search(r"\(\d{4}\)", item) is not None)
        or (" et al" in normalized and len(item.split()) < 14 and not method_reference)
    )


def mostly_numbers(item: str) -> bool:
    alnum = [char for char in item if char.isalnum()]
    if not alnum:
        return True
    digit_ratio = sum(char.isdigit() for char in alnum) / len(alnum)
    numeric_tokens = len(re.findall(r"\b\d+(?:[.,:-]\d+)*\b", item))
    word_tokens = len(re.findall(r"[A-Za-z][A-Za-z-]*", item))
    return digit_ratio > 0.35 or (numeric_tokens >= max(3, word_tokens))


def looks_like_raw_table_dump(item: str) -> bool:
    normalized = item.casefold()
    metric_tokens = len(re.findall(r"\b(?:acc|f1|precision|recall|auc|exact|model|task|count|total)\b", normalized))
    decimal_tokens = len(re.findall(r"\b\d+\.\d+\b", normalized))
    spaced_letter_tokens = len(re.findall(r"(?<![A-Za-z])[A-Za-z](?![A-Za-z])", item))
    return (
        normalized.startswith(("table ", "figure ", "fig."))
        or (metric_tokens >= 5 and decimal_tokens >= 3)
        or len(re.findall(r"\b\d{1,3},\d{3}\b", item)) >= 3
        or spaced_letter_tokens >= 8
    )


def looks_like_bad_method(item: str) -> bool:
    normalized = item.casefold()
    if re.search(r"^\s*~?\d[\d,.\s-]*(?:papers|abstracts|samples|entities|relations|models)\b", normalized):
        return True
    if re.search(
        r"\b(?:resulting in|total collection|created an online demo|potentially increases noise|"
        r"relationship indicates|evaluatedon|similarwith|enhancedby)\b",
        normalized,
    ):
        return True
    if "relationship" in normalized and "relation extraction" not in normalized:
        return True
    if normalized.startswith(("against ", "to ", "while ", "which ", "demonstrate how", "using a proprietary")):
        return True
    if normalized.startswith("far left") or ") is prompted" in normalized:
        return True
    if len(item.split()) > 14:
        return True
    return not any(keyword in normalized for keyword in METHOD_KEYWORDS) and not is_known_short_term(item)


def looks_like_bad_dataset(item: str) -> bool:
    normalized = item.casefold().strip(" .")
    invalid_exact = {
        "sota pipeline",
        "nlp-specific",
        "acl",
        "ml domains",
        "text-mined",
        "doping-json models",
    }
    if normalized in invalid_exact or normalized.endswith(" domains"):
        return True
    if "pipeline" in normalized or normalized.endswith(" models"):
        return True
    has_dataset_keyword = any(keyword in normalized for keyword in DATASET_KEYWORDS)
    has_known_name = any(dataset.casefold() == normalized for dataset in DATASET_LEXICON)
    has_name_shape = bool(re.search(r"[A-Z]{2,}|[A-Z][a-z]+[A-Z]|\d|[-_]", item))
    return not (has_dataset_keyword or has_known_name or has_name_shape)


def looks_like_bad_claim(item: str) -> bool:
    normalized = item.casefold()
    if any(
        phrase in normalized
        for phrase in (
            "author contributions",
            "class support",
            "funding",
            "e-mail",
            "relationship indicates",
            "similarwith",
            "evaluatedon",
            "enhancedby",
            "randomly shuffled and split",
        )
    ):
        return True
    if re.match(r"^(?:[A-Z]\.)?\d+(?:\.\d+)*\s+", item):
        return True
    claim_signal = any(keyword in normalized for keyword in CLAIM_KEYWORDS) or any(
        keyword in normalized
        for keyword in ("demonstrate", "preserves", "provides", "supports", "represents", "aims", "seeks")
    )
    return not claim_signal


def looks_like_bad_result(item: str) -> bool:
    normalized = item.casefold()
    if normalized.startswith(("introduction ", "related work ")) or re.match(r"^[a-z]\.\d+", normalized):
        return True
    if any(
        phrase in normalized
        for phrase in (
            "relationship indicates",
            "entity relation annotation",
            "publication landscape",
            "to systematically evaluate",
            "analysis for task evaluation",
            "wordtable",
            "overview of approaches tested",
            "task schema training samples",
        )
    ):
        return True
    if " f representing " in f" {normalized} " or normalized.endswith("wrt"):
        return True
    return not any(keyword in normalized for keyword in RESULT_KEYWORDS)


def looks_like_bad_limitation(item: str) -> bool:
    normalized = item.casefold()
    if re.search(
        r"\b(?:overcoming|addressing|overcome|addresses?|can address)\s+"
        r"(?:these|the|such|this|its own)?\s*limitations\b",
        normalized,
    ):
        return True
    if normalized.startswith("to address this limitation"):
        return True
    if any(phrase in normalized for phrase in ("relationship indicates", "enhancedby", "evaluatedon")):
        return True
    return not any(keyword in normalized for keyword in LIMITATION_KEYWORDS)


def item_key(item: str) -> str:
    """Stable deduplication key."""
    return re.sub(r"[^a-z0-9]+", " ", item.casefold()).strip()


def llm_extraction_prompt(text: str) -> str:
    """Return an optional LLM prompt for schema-compatible extraction."""
    return f"""You are extracting structured knowledge from a scientific paper abstract.

Return strict JSON with this schema:
{{
  "paper_type": "empirical | theoretical | survey | methods | benchmark",
  "methods": ["method or model names"],
  "datasets": ["dataset, corpus, benchmark, or study population names"],
  "key_claims": ["central scientific claims, not generic background"],
  "results": ["quantitative or qualitative findings with metrics when available"],
  "limitations": ["explicit limitations, assumptions, or failure modes"],
  "confidence": 0.0
}}

Rules:
- Prefer exact phrases from the abstract.
- Use empty lists when evidence is absent.
- Do not invent datasets, metrics, or limitations.
- Keep each list item concise and self-contained.
- Set confidence based on evidence density and extraction ambiguity.

Abstract:
\"\"\"{text.strip()}\"\"\"
"""


def estimate_extraction_confidence(
    methods: list[str],
    datasets: list[str],
    key_claims: list[str],
    results: list[str],
    limitations: list[str],
) -> float:
    """Estimate confidence from field coverage and evidence density."""
    field_presence = [
        bool(methods),
        bool(datasets),
        bool(key_claims),
        bool(results),
        bool(limitations),
    ]
    coverage = sum(field_presence) / len(field_presence)
    density_bonus = min(0.2, 0.02 * sum(len(field) for field in [methods, datasets, results]))
    return round(min(0.95, 0.45 + 0.35 * coverage + density_bonus), 3)


def _split_candidate_list(phrase: str) -> list[str]:
    phrase = re.sub(r"^(?:a|an|the|our)\s+", "", phrase.strip(), flags=re.IGNORECASE)
    phrase = re.sub(r"\b(?:for|on|with)\b.*$", "", phrase, flags=re.IGNORECASE).strip()
    parts = re.split(r",|\band\b", phrase)
    candidates: list[str] = []
    for part in parts:
        candidate = re.sub(r"^(?:a|an|the|our)\s+", "", part.strip(), flags=re.IGNORECASE)
        if not _is_noisy_method_candidate(candidate):
            candidates.append(candidate)
    return candidates


def _split_dataset_candidates(phrase: str) -> list[str]:
    phrase = re.sub(r"\b(?:with|using|where|which|that)\b.*$", "", phrase, flags=re.IGNORECASE)
    parts = re.split(r",|;|\band\b", phrase)
    candidates: list[str] = []
    for part in parts:
        candidate = re.sub(
            r"\b(?:achieves?|showing|corroborates?|improves?|reduces?|increases?|reports?|finds?)\b.*$",
            "",
            part.strip(" .:()[]"),
            flags=re.IGNORECASE,
        ).strip(" .:()[]")
        known_matches = _known_datasets_in_phrase(candidate)
        if known_matches:
            candidates.extend(known_matches)
        elif candidate:
            candidates.append(candidate)
    return candidates


def _clean_phrases(
    phrases: Iterable[str],
    max_items: int,
    strip_articles: bool = False,
) -> list[str]:
    cleaned: list[str] = []
    for phrase in phrases:
        item = re.sub(r"\s+", " ", str(phrase)).strip(" .;:,")
        if len(item) < 3:
            continue
        if strip_articles and item.casefold().startswith(("the ", "a ", "an ")):
            item = re.sub(r"^(the|a|an)\s+", "", item, flags=re.IGNORECASE)
        cleaned.append(item)
    return normalize_list(cleaned)[:max_items]


def _drop_subsumed(phrases: list[str]) -> list[str]:
    """Remove generic method names when a more specific phrase is present."""
    kept: list[str] = []
    for phrase in phrases:
        normalized = phrase.casefold()
        is_subsumed = any(
            normalized != other.casefold() and normalized in other.casefold()
            for other in phrases
        )
        if not is_subsumed:
            kept.append(phrase)
    return normalize_list(kept)


def _is_noisy_method_candidate(value: str) -> bool:
    normalized = value.strip().casefold()
    return (
        not normalized
        or normalized.startswith(("across ", "relative ", "between ", "that ", "whether "))
        or normalized.startswith(("benchmark suite", "schema-aware parser that"))
        or normalized.endswith((" dataset", " datasets", " benchmark", " benchmarks", " corpus"))
        or normalized in {"method", "approach", "framework", "model", "baseline", "baselines"}
        or normalized in {"common train-test splits", "metrics", "uncertainty reporting"}
    )


def _is_dataset_like(value: str) -> bool:
    candidate = value.strip(" .:()[]")
    normalized = candidate.casefold()
    if not candidate or len(candidate) > 120:
        return False
    if any(dataset.casefold() == normalized for dataset in DATASET_LEXICON):
        return True
    if candidate[0].islower() or normalized.startswith(("the ", "this ", "our ", "system ", "model ", "method ")):
        return False
    has_dataset_shape = bool(re.search(r"[A-Z]{2,}|[A-Z][a-z]+[A-Z]|\d|[-_]", candidate))
    generic_noise = normalized in {"the", "this", "our", "a", "an", "datasets", "benchmarks"}
    return has_dataset_shape and not generic_noise


def _known_datasets_in_phrase(value: str) -> list[str]:
    matches: list[str] = []
    for dataset in sorted(DATASET_LEXICON, key=len, reverse=True):
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(dataset)}(?![A-Za-z0-9])", value):
            _append_dataset_candidate(matches, dataset)
    return matches


def _append_dataset_candidate(datasets: list[str], candidate: str) -> None:
    cleaned = candidate.strip(" .:()[]")
    normalized = cleaned.casefold()
    if not cleaned:
        return
    if any(normalized == existing.casefold() or normalized in existing.casefold() for existing in datasets):
        return
    datasets.append(cleaned)


def _flatten(values: Iterable[str | list[str]]) -> list[str]:
    flattened: list[str] = []
    for value in values:
        if isinstance(value, list):
            flattened.extend(value)
        else:
            flattened.append(value)
    return flattened
