"""Okapi BM25 lexical retrieval (implemented here so every scoring step is visible and testable)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from autocontext.index.text import tokenize


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 needs at least one document")
        self.k1, self.b = k1, b
        self.doc_terms = [Counter(tokenize(d)) for d in documents]
        self.doc_len = np.array([sum(c.values()) for c in self.doc_terms], dtype=float)
        self.avgdl = float(self.doc_len.mean()) or 1.0
        df: Counter[str] = Counter()
        for terms in self.doc_terms:
            df.update(terms.keys())
        n = len(documents)
        # BM25+ style idf floor at zero avoids negative weights for very common terms.
        self.idf = {t: max(0.0, math.log((n - f + 0.5) / (f + 0.5) + 1.0)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.doc_terms))
        terms = tokenize(query)
        if not terms:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avgdl)
        for term in set(terms):
            idf = self.idf.get(term)
            if not idf:
                continue
            tf = np.array([d.get(term, 0) for d in self.doc_terms], dtype=float)
            out += idf * tf * (self.k1 + 1) / (tf + norm)
        return out

    def term_weight(self, term: str) -> float:
        return self.idf.get(term, 0.0)
