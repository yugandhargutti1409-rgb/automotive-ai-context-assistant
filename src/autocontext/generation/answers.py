"""Grounded answers built from retrieved chunks.

The default generator is extractive: it quotes the knowledge-base sentences that best answer
the question and cites each one. No language model is involved, and the UI labels it so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from autocontext.index.embeddings import Embedder
from autocontext.index.text import tokenize
from autocontext.retrieval.retrievers import ScoredChunk

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
INSUFFICIENT = (
    "I don't have enough information in the knowledge base to answer that reliably. "
    "The assistant covers EV charging, batteries, efficiency, driver assistance, infotainment, "
    "software updates, specifications, general maintenance concepts and intelligent mobility."
)


@dataclass(frozen=True)
class Source:
    number: int
    chunk_id: str
    doc_id: str
    title: str
    section: str
    quote: str
    similarity: float | None


@dataclass
class Answer:
    status: str  # "answered", "insufficient_information", "refused"
    text: str
    mode: str  # "extractive", "llm:<model>", "none"
    sources: list[Source] = field(default_factory=list)
    explanation: str | None = None  # LLM-generated text, kept apart from quoted evidence
    confidence: str = "none"  # "high", "medium", "low", "none"
    notes: list[str] = field(default_factory=list)

    @property
    def cited_doc_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(s.doc_id for s in self.sources))


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if len(s.split()) >= 4]


def confidence_label(top_similarity: float, threshold: float) -> str:
    if top_similarity >= threshold + 0.25:
        return "high"
    if top_similarity >= threshold + 0.1:
        return "medium"
    return "low"


def extractive_answer(
    question: str,
    hits: list[ScoredChunk],
    embedder: Embedder,
    max_chunks: int = 4,
    max_sentences: int = 4,
    per_chunk: int = 2,
) -> tuple[str, list[Source]]:
    """Pick the sentences most similar to the question from the top chunks and cite them."""
    candidates: list[tuple[int, str]] = []
    for ci, hit in enumerate(hits[:max_chunks]):
        candidates.extend((ci, s) for s in split_sentences(hit.chunk.text))
    if not candidates:
        return "", []
    q_terms = set(tokenize(question))
    vectors = embedder.embed([question] + [s for _, s in candidates])
    sims = vectors[1:] @ vectors[0]
    overlap = np.array([len(q_terms & set(tokenize(s))) / (len(q_terms) or 1) for _, s in candidates])
    rank_bonus = np.array([0.05 * (max_chunks - ci) / max_chunks for ci, _ in candidates])
    score = sims + 0.2 * overlap + rank_bonus

    chosen: list[int] = []
    per: dict[int, int] = {}
    for i in np.argsort(-score):
        ci = candidates[i][0]
        if per.get(ci, 0) >= per_chunk:
            continue
        if any(float(vectors[1 + i] @ vectors[1 + j]) > 0.9 for j in chosen):
            continue  # near-duplicate sentence
        chosen.append(int(i))
        per[ci] = per.get(ci, 0) + 1
        if len(chosen) == max_sentences:
            break

    numbers: dict[int, int] = {}
    sources: list[Source] = []
    parts: list[str] = []
    for i in chosen:
        ci, sentence = candidates[i]
        if ci not in numbers:
            hit = hits[ci]
            numbers[ci] = len(numbers) + 1
            sources.append(
                Source(
                    numbers[ci],
                    hit.chunk.chunk_id,
                    hit.chunk.doc_id,
                    hit.chunk.title,
                    hit.chunk.section,
                    hit.chunk.text,
                    hit.similarity,
                )
            )
        parts.append(f"{sentence} [{numbers[ci]}]")
    return " ".join(parts), sources
