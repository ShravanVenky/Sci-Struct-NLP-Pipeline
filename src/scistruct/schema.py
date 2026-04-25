"""Structured output schema for SciStruct."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence


def normalize_list(values: Sequence[str] | None) -> list[str]:
    """Return stripped, deduplicated strings while preserving input order."""
    if not values:
        return []

    seen: set[str] = set()
    normalized: list[str] = []
    for value in values:
        item = str(value).strip()
        key = item.casefold()
        if item and key not in seen:
            normalized.append(item)
            seen.add(key)
    return normalized


@dataclass(slots=True)
class StructuredPaper:
    """Schema-first representation of extracted scientific-paper knowledge."""

    paper_id: str
    title: str
    paper_type: str
    methods: list[str] = field(default_factory=list)
    datasets: list[str] = field(default_factory=list)
    key_claims: list[str] = field(default_factory=list)
    results: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    embedding_ready_summary: str = ""
    confidence: float = 0.0

    def __post_init__(self) -> None:
        """Normalize list fields after dataclass initialization."""
        self.methods = normalize_list(self.methods)
        self.datasets = normalize_list(self.datasets)
        self.key_claims = normalize_list(self.key_claims)
        self.results = normalize_list(self.results)
        self.limitations = normalize_list(self.limitations)
        self.confidence = round(float(max(0.0, min(1.0, self.confidence))), 3)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the dataclass to a JSON-compatible dictionary."""
        return asdict(self)
