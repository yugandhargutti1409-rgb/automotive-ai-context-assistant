"""JSON-ready views of assistant objects, shared by the API and the Streamlit app."""

from __future__ import annotations

from autocontext.assistant import AssistantResponse
from autocontext.memory.sessions import Turn
from autocontext.retrieval.retrievers import RetrievalResult


def turn_to_dict(turn: Turn) -> dict:
    return {
        "question": turn.question,
        "retrieval_query": turn.retrieval_query,
        "status": turn.status,
        "cited_doc_ids": list(turn.cited_doc_ids),
        "carried_terms": list(turn.carried_terms),
    }


def retrieval_to_dict(result: RetrievalResult) -> dict:
    return {
        "query": result.query,
        "method": result.method,
        "top_similarity": round(result.top_similarity, 4),
        "latency_ms": round(result.latency_ms, 1),
        "hits": [
            {
                "rank": h.rank,
                "chunk_id": h.chunk.chunk_id,
                "doc_id": h.chunk.doc_id,
                "title": h.chunk.title,
                "section": h.chunk.section,
                "score": round(h.score, 4),
                "bm25_rank": h.bm25_rank,
                "dense_rank": h.dense_rank,
                "similarity": None if h.similarity is None else round(h.similarity, 4),
                "text": h.chunk.text,
            }
            for h in result.hits
        ],
    }


def response_to_dict(r: AssistantResponse) -> dict:
    a = r.answer
    return {
        "session_id": r.session_id,
        "question": r.question,
        "answer": {
            "status": a.status,
            "text": a.text,
            "mode": a.mode,
            "generated_by_language_model": a.mode not in ("extractive", "none"),
            "explanation": a.explanation,
            "confidence": a.confidence,
            "notes": a.notes,
            "sources": [
                {
                    "number": s.number,
                    "chunk_id": s.chunk_id,
                    "doc_id": s.doc_id,
                    "title": s.title,
                    "section": s.section,
                    "quote": s.quote,
                    "similarity": None if s.similarity is None else round(s.similarity, 4),
                }
                for s in a.sources
            ],
        },
        "context": {
            "is_follow_up": r.context.is_follow_up,
            "reason": r.context.reason,
            "retrieval_query": r.context.retrieval_query,
            "carried_terms": list(r.context.carried_terms),
        },
        "retrieval": retrieval_to_dict(r.retrieval) if r.retrieval else None,
        "memory": [turn_to_dict(t) for t in r.memory],
        "support": {k: round(v, 4) for k, v in r.support.items()},
        "latency_ms": {k: round(v, 1) for k, v in r.latency_ms.items()},
    }
