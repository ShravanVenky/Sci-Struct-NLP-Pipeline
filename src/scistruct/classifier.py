"""Lightweight scientific paper type classifier."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping


@dataclass(frozen=True, slots=True)
class PaperTypePrediction:
    """Predicted paper type with a simple confidence score."""

    label: str
    confidence: float
    scores: dict[str, float]


KEYWORD_WEIGHTS: Mapping[str, Mapping[str, float]] = {
    "empirical": {
        "experiment": 2.0,
        "experiments": 2.0,
        "evaluate": 1.4,
        "evaluated": 1.4,
        "evaluation": 1.2,
        "validation": 1.4,
        "dataset": 1.2,
        "datasets": 1.2,
        "f1": 1.8,
        "precision": 1.5,
        "recall": 1.5,
        "baseline": 1.3,
        "baselines": 1.3,
        "performance": 1.2,
        "manual annotation": 1.6,
        "training set": 1.6,
        "trained": 1.2,
        "ablation": 1.5,
        "outperform": 1.4,
        "improves": 1.3,
        "clinical": 1.0,
        "assays": 1.0,
    },
    "theoretical": {
        "derive": 2.6,
        "theory": 2.4,
        "theorem": 2.2,
        "proof": 2.2,
        "bound": 2.0,
        "bounds": 2.0,
        "rademacher": 2.2,
        "pac-bayes": 2.2,
        "latent": 0.8,
        "model": 0.2,
    },
    "survey": {
        "survey": 3.0,
        "review": 2.4,
        "reviews": 2.4,
        "taxonomy": 2.2,
        "literature": 1.8,
        "organizes": 1.2,
        "field": 0.8,
    },
    "methods": {
        "introduce": 2.3,
        "propose": 2.1,
        "parser": 2.0,
        "framework": 1.6,
        "architecture": 1.5,
        "schema-aware": 1.4,
        "layout-aware": 1.4,
        "decoding": 1.0,
        "pipeline": 1.0,
    },
    "benchmark": {
        "benchmark": 3.0,
        "benchmarking": 3.0,
        "suite": 2.0,
        "standardizes": 1.8,
        "train-test": 1.4,
        "metrics": 1.2,
        "baselines": 1.2,
        "compare": 1.0,
        "compares": 1.0,
    },
}


def classify_paper_type(text: str) -> PaperTypePrediction:
    """Classify a paper as empirical, theoretical, survey, methods, or benchmark."""
    normalized = text.casefold()
    scores = {label: 0.1 for label in KEYWORD_WEIGHTS}
    empirical_evidence = 0

    for label, keywords in KEYWORD_WEIGHTS.items():
        for keyword, weight in keywords.items():
            pattern = rf"(?<![a-z0-9]){re.escape(keyword.casefold())}(?![a-z0-9])"
            matches = len(re.findall(pattern, normalized))
            scores[label] += matches * weight
            if label == "empirical" and matches:
                empirical_evidence += matches

    if re.search(r"\b(we present|we introduce|we propose)\b", normalized):
        scores["methods"] += 0.9
    if re.search(r"\b(results?|achieves?|improves?|reduces?)\b", normalized):
        scores["empirical"] += 0.5
        empirical_evidence += 1
    if re.search(r"\b(f\s*[- ]?\s*1|macro[- ]?f\s*[- ]?\s*1)\b", normalized):
        scores["empirical"] += 1.2
        empirical_evidence += 1
    if re.search(r"\b(training|test|validation)\s+(set|split|data)\b", normalized):
        scores["empirical"] += 1.3
        empirical_evidence += 1
    if re.search(r"\b(manually?|gold[- ]standard)\s+annotat", normalized):
        scores["empirical"] += 1.4
        empirical_evidence += 1
    if re.search(r"\b(benchmark suite|evaluation protocol|leaderboard)\b", normalized):
        scores["benchmark"] += 1.0

    label = max(scores, key=scores.get)
    strong_benchmark_signal = re.search(
        r"\b(benchmark|benchmarking|benchmark dataset|benchmark suite|leaderboard)\b",
        normalized,
    )
    strong_survey_signal = re.search(
        r"\b(survey|systematic review|literature review|taxonomy)\b",
        normalized,
    )
    if strong_benchmark_signal and scores["benchmark"] >= 8.0:
        label = "benchmark"
    if strong_survey_signal and scores["survey"] >= scores["benchmark"] + 3.0:
        label = "survey"
    if empirical_evidence >= 3 and label in {"theoretical", "methods"}:
        survey_or_benchmark = max(scores["survey"], scores["benchmark"])
        method_margin = scores["methods"] - scores["empirical"]
        if survey_or_benchmark < scores["empirical"] + 2.0 and method_margin <= 1.5:
            label = "empirical"

    total = sum(scores.values())
    raw_confidence = scores[label] / total if total else 0.0
    confidence = min(0.97, max(0.35, raw_confidence + 0.35))
    return PaperTypePrediction(
        label=label,
        confidence=round(confidence, 3),
        scores={key: round(value, 3) for key, value in scores.items()},
    )
