"""Tokenisation shared by BM25, query rewriting and answer extraction."""

from __future__ import annotations

import re

TOKEN = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")

STOPWORDS = frozenset(
    """a about above after again against all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have having he
    her here hers him his how i if in into is it its itself just me more most my no nor not now of off on once
    only or other our out over own same she should so some such than that the their them then there these they
    this those through to too under until up very was we were what when where which while who whom why will with
    would you your yours compare compared comparison versus vs tell explain please does do""".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens without stopwords; keeps terms such as 'v2g', '0-100' and '7.4'."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def chunk_search_text(title: str, section: str, text: str) -> str:
    """Title and section headings carry much of a chunk's meaning, so both retrievers see them."""
    return f"{title}. {section}. {text}"
