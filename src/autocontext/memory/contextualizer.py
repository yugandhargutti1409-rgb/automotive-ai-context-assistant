"""Turns a follow-up question into a self-contained retrieval query.

A question such as "How does cold weather affect it?" cannot be answered on its own: "it"
refers to the previous turn. The contextualiser detects follow-ups and appends the most
informative terms of recent turns (weighted by BM25 idf and recency) to the query used for
retrieval. The user's wording is kept unchanged for the answer; only retrieval sees the
expanded query, and the UI shows exactly which terms were carried over.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from autocontext.index.bm25 import BM25
from autocontext.index.text import tokenize
from autocontext.memory.sessions import Turn

ANAPHORA = re.compile(r"\b(it|its|it's|that|this|these|those|they|them|their|there|same|one|ones)\b", re.I)
FOLLOW_UP_START = re.compile(
    r"^\s*(and|but|also|so|then|what about|how about|and what|compare|compared|versus|vs\.?|why|"
    r"in that case|what if|is that|does that|can it|is it|how much|how long)\b",
    re.I,
)


@dataclass(frozen=True)
class ContextualQuery:
    question: str
    retrieval_query: str
    is_follow_up: bool
    carried_terms: tuple[str, ...]
    reason: str


class Contextualizer:
    def __init__(self, bm25: BM25, context_turns: int = 2, max_carry_terms: int = 6, short_query_terms: int = 3):
        self.bm25 = bm25
        self.context_turns = context_turns
        self.max_carry_terms = max_carry_terms
        self.short_query_terms = short_query_terms

    def detect(self, question: str, history: list[Turn]) -> tuple[bool, str]:
        if self.context_turns == 0 or not any(t.status == "answered" for t in history):
            return False, "no answered previous turns"
        if ANAPHORA.search(question):
            return True, "refers back (pronoun or demonstrative)"
        if FOLLOW_UP_START.search(question):
            return True, "starts like a follow-up"
        if len(tokenize(question)) <= self.short_query_terms:
            return True, "too short to stand alone"
        return False, "self-contained question"

    def carry_terms(self, question: str, history: list[Turn]) -> tuple[str, ...]:
        own = set(tokenize(question))
        weights: dict[str, float] = {}
        # Only answered turns define the topic; refused or unanswerable turns must not leak forward.
        recent = [t for t in history if t.status == "answered"][-self.context_turns :]
        for age, turn in enumerate(reversed(recent)):
            recency = 1.0 / (age + 1)
            # The user's own earlier wording is the best signal of the topic.
            for term in set(tokenize(turn.question)):
                if term not in own:
                    weights[term] = weights.get(term, 0.0) + recency * self.bm25.term_weight(term)
        ranked = sorted((t for t, w in weights.items() if w > 0), key=lambda t: (-weights[t], t))
        return tuple(ranked[: self.max_carry_terms])

    def contextualize(self, question: str, history: list[Turn]) -> ContextualQuery:
        follow_up, reason = self.detect(question, history)
        if not follow_up:
            return ContextualQuery(question, question, False, (), reason)
        carried = self.carry_terms(question, history)
        query = f"{question} {' '.join(carried)}".strip() if carried else question
        return ContextualQuery(question, query, True, carried, reason)
