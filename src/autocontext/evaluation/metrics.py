"""Retrieval and answer metrics. Relevance is judged at document level: a retrieved chunk counts
as relevant when its document is one of the turn's relevant documents."""

from __future__ import annotations

import math

import numpy as np


def recall_at_k(retrieved_docs: list[str], relevant: set[str], k: int) -> float:
    """Share of relevant documents that appear among the first k distinct retrieved documents."""
    if not relevant:
        raise ValueError("recall needs at least one relevant document")
    return len(set(retrieved_docs[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved_docs: list[str], relevant: set[str], k: int) -> float:
    return float(bool(set(retrieved_docs[:k]) & relevant))


def precision_at_k(chunk_docs: list[str], relevant: set[str], k: int) -> float:
    """Share of the top-k retrieved chunks whose document is relevant."""
    top = chunk_docs[:k]
    return sum(d in relevant for d in top) / k if k else 0.0


def reciprocal_rank(chunk_docs: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(chunk_docs, start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 5000, seed: int = 0) -> dict:
    """Mean of (a - b) with a 95 % percentile bootstrap interval over paired items."""
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be non-empty and equal length")
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return {
        "mean": float(diff.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "n": len(diff),
    }


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else math.nan
