"""Offline semantic search with TF-IDF embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(slots=True)
class VectorIndex:
    """In-memory TF-IDF vector index."""

    vectorizer: TfidfVectorizer
    matrix: Any
    papers: list[dict[str, Any]]
    texts: list[str]


def build_vector_index(papers: Sequence[Mapping[str, Any]]) -> VectorIndex:
    """Build an offline semantic index over structured paper summaries."""
    paper_dicts = [dict(paper) for paper in papers]
    texts = [_paper_to_embedding_text(paper) for paper in paper_dicts]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
    matrix = vectorizer.fit_transform(texts)
    return VectorIndex(vectorizer=vectorizer, matrix=matrix, papers=paper_dicts, texts=texts)


def search_similar(query: str, index: VectorIndex, top_k: int = 3) -> list[dict[str, Any]]:
    """Return the most similar papers for a query using cosine similarity."""
    query_vector = index.vectorizer.transform([query])
    scores = cosine_similarity(query_vector, index.matrix).ravel()
    ranked_indices = scores.argsort()[::-1][:top_k]

    results: list[dict[str, Any]] = []
    for rank, paper_index in enumerate(ranked_indices, start=1):
        paper = index.papers[int(paper_index)]
        results.append(
            {
                "rank": rank,
                "paper_id": paper["paper_id"],
                "title": paper["title"],
                "paper_type": paper["paper_type"],
                "score": round(float(scores[int(paper_index)]), 3),
            }
        )
    return results


def _paper_to_embedding_text(paper: Mapping[str, Any]) -> str:
    fields = [
        paper.get("title", ""),
        paper.get("paper_type", ""),
        paper.get("embedding_ready_summary", ""),
        " ".join(paper.get("methods", [])),
        " ".join(paper.get("datasets", [])),
        " ".join(paper.get("key_claims", [])),
        " ".join(paper.get("results", [])),
    ]
    return " ".join(str(field) for field in fields if field)
