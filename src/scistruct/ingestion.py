"""Plain-text and PDF ingestion utilities for real scientific papers."""

from __future__ import annotations

from pathlib import Path
import re
import warnings


MIN_PDF_TEXT_CHARS = 500
TITLE_MAX_CHARS = 160


def read_txt(path: Path) -> str:
    """Read a UTF-8 text paper, falling back to a permissive decode."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    """Extract text from a text-based PDF with pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError("pypdf is required for PDF ingestion. Run: pip install -r requirements.txt") from exc

    try:
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        warnings.warn(
            f"Failed to extract text from {path}. OCR may be needed. Details: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        return ""

    text = "\n".join(pages).strip()
    if len(text) < MIN_PDF_TEXT_CHARS:
        warnings.warn(
            f"Extracted very little text from {path}. "
            "This may be a scanned PDF; OCR may be needed.",
            RuntimeWarning,
            stacklevel=2,
        )
    return text


def clean_scientific_text(text: str) -> str:
    """Normalize scientific text while preserving sentence and section boundaries."""
    text = normalize_pdf_text(text)
    text = re.sub(r"-\s*\n\s*", "", text)
    text = "\n".join(
        line for line in (clean_text_line(line) for line in text.splitlines())
        if line and not is_page_noise(line)
    )
    text = re.sub(r"(?<=[a-z])\.(?=[A-Z])", ". ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)
    text = re.sub(r"([A-Za-z])\s{2,}([A-Za-z])", r"\1 \2", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 500) -> list[str]:
    """Split long paper text into overlapping chunks for bounded extraction."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(start + max_chars, len(cleaned))
        if end < len(cleaned):
            boundary = max(
                cleaned.rfind("\n\n", start, end),
                cleaned.rfind(". ", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary + 1

        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def make_paper_record_from_file(path: Path) -> dict:
    """Create a SciStruct paper record from a local PDF or TXT file."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.casefold()
    if suffix == ".txt":
        raw_text = read_txt(path)
    elif suffix == ".pdf":
        raw_text = read_pdf(path)
    else:
        raise ValueError(f"Unsupported file type '{path.suffix}'. Use .pdf or .txt.")

    cleaned_text = clean_scientific_text(raw_text)
    title = infer_title(raw_text, path)
    paper_id = slugify(path.stem)
    abstract = infer_abstract_like_preview(cleaned_text)

    return {
        "paper_id": paper_id,
        "title": title,
        "abstract": abstract,
        "full_text": cleaned_text,
        "source_path": str(path),
        "input_type": suffix.lstrip("."),
    }


def infer_title(text: str, path: Path) -> str:
    """Infer a readable title from metadata-like lines or the filename."""
    lines = [clean_text_line(line) for line in normalize_pdf_text(text).splitlines()]
    lines = [line for line in lines if line]

    explicit_title = title_from_labeled_line(lines)
    if explicit_title:
        return explicit_title

    for index, line in enumerate(lines[:50]):
        if not is_meaningful_title_line(line):
            continue
        candidate_lines = [line]
        for next_line in lines[index + 1 : index + 4]:
            if is_title_continuation(next_line, candidate_lines):
                candidate_lines.append(next_line)
            else:
                break
        candidate = clean_title(" ".join(candidate_lines))
        if candidate:
            return candidate

    return clean_title(path.stem) or "Untitled Paper"


def clean_title(value: str) -> str:
    """Return a readable paper title capped at a reviewer-friendly length."""
    title = normalize_pdf_text(value)
    title = re.sub(r"^title\s*[:.-]\s*", "", title, flags=re.IGNORECASE)
    title = re.sub(r"https?://\S+", "", title, flags=re.IGNORECASE)
    title = re.sub(r"\bdoi\s*[:.]?\s*\S+", "", title, flags=re.IGNORECASE)
    title = title.replace("_", " ").replace("-", " ")
    title = re.sub(r"\s+", " ", title)
    title = title.strip(" .,:;|-")
    title = re.sub(r"[⋆*†‡§]+$", "", title).strip()
    if title.casefold().startswith(("article ", "nature communications", "arxiv:")):
        return ""
    if _looks_like_boilerplate(title):
        return ""
    if len(title) > TITLE_MAX_CHARS:
        title = title[:TITLE_MAX_CHARS].rsplit(" ", 1)[0].strip(" .,:;|-")
    return title


def infer_abstract_like_preview(text: str, max_chars: int = 2500) -> str:
    """Return an abstract-sized preview for compatibility with sample records."""
    abstract_match = re.search(
        r"\babstract\b\s*[:.-]?\s*(.+?)(?:\n\s*\b(?:1\s+)?introduction\b|\n\s*keywords?\b|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if abstract_match:
        return abstract_match.group(1).strip()[:max_chars]
    return text[:max_chars].strip()


def slugify(value: str) -> str:
    """Create a stable paper id from a filename."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower()
    return slug or "paper"


def normalize_pdf_text(text: str) -> str:
    """Normalize common PDF extraction artifacts without changing meaning."""
    replacements = {
        "\x00": " ",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "–": "-",
        "−": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def clean_text_line(value: str) -> str:
    """Clean one extracted PDF/TXT line."""
    value = normalize_pdf_text(value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def title_from_labeled_line(lines: list[str]) -> str:
    """Prefer an explicit Title: line when available."""
    for index, line in enumerate(lines[:50]):
        if not re.match(r"^title\s*:", line, flags=re.IGNORECASE):
            continue
        candidate = re.sub(r"^title\s*:\s*", "", line, flags=re.IGNORECASE).strip()
        if index + 1 < len(lines) and is_title_continuation(lines[index + 1], [candidate]):
            candidate = f"{candidate} {lines[index + 1]}"
        cleaned = clean_title(candidate)
        if cleaned:
            return cleaned
    return ""


def is_meaningful_title_line(value: str) -> bool:
    """Return true for lines that can plausibly start a paper title."""
    cleaned = clean_title(value)
    if not cleaned:
        return False
    if len(cleaned) < 8 or len(cleaned.split()) < 2:
        return False
    if looks_like_author_or_affiliation(cleaned):
        return False
    return True


def is_title_continuation(value: str, current_lines: list[str]) -> bool:
    """Decide whether a following line continues a wrapped title."""
    candidate = clean_title(value)
    if not candidate:
        return False
    if looks_like_author_or_affiliation(candidate):
        return False
    if candidate.casefold() in {"abstract", "keywords"}:
        return False
    combined_length = len(" ".join([*current_lines, candidate]))
    if combined_length > TITLE_MAX_CHARS:
        return False
    word_count = len(candidate.split())
    return word_count <= 8 and not candidate.endswith(".")


def looks_like_author_or_affiliation(value: str) -> bool:
    """Detect author, email, affiliation, and venue metadata lines."""
    normalized = value.casefold()
    return (
        "@" in value
        or "†" in value
        or "university" in normalized
        or "institute" in normalized
        or "department" in normalized
        or "published in" in normalized
        or bool(re.search(r"\b\d{4,}\b", value))
        or bool(re.search(r"[A-Za-z]\d\b", value))
        or ("," in value and len(value.split()) <= 16)
        or bool(re.search(r"\b[a-z]\.\s*[a-z]", normalized))
    )


def is_page_noise(value: str) -> bool:
    """Remove recurring page headers, standalone identifiers, and PDF boilerplate."""
    normalized = value.casefold().strip()
    return (
        not normalized
        or normalized in {"abstract", "references", "acknowledgements", "check for updates"}
        or normalized.startswith(("arxiv:", "doi:", "article https://doi.org"))
        or normalized.startswith("nature communications|")
        or "downloaded from" in normalized
        or bool(re.fullmatch(r"\d+\s*", normalized))
        or bool(re.fullmatch(r"[\d\s():,;.-]{8,}", normalized))
        or bool(re.fullmatch(r"\d+\s+[A-Z][A-Za-z.-]+ et al\.", value))
    )


def _looks_like_boilerplate(value: str) -> bool:
    normalized = value.casefold()
    return (
        normalized in {"abstract", "introduction", "references", "keywords"}
        or normalized.startswith(("arxiv:", "doi:", "http://", "https://", "article https://doi.org"))
        or "doi.org" in normalized
        or "nature communications" in normalized
        or len(value.split()) > 28
    )
