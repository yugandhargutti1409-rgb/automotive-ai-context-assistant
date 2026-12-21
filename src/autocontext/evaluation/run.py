"""Runs an evaluation split through the real assistant and writes a JSON report.

Each conversation runs turn by turn in a fresh session, so follow-up questions are resolved
from the session's own memory exactly as in the app. Thresholds come from configs/frozen.json,
which is written by `calibrate` on the dev split only.
"""

from __future__ import annotations

import json
import platform
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from autocontext.assistant import Assistant
from autocontext.config import FROZEN_CONFIG, PROJECT_ROOT, Settings, load_settings
from autocontext.evaluation.metrics import (
    hit_at_k,
    paired_bootstrap_ci,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    wilson_interval,
)
from autocontext.index.store import KnowledgeIndex
from autocontext.retrieval.retrievers import METHODS

EVAL_DIR = PROJECT_ROOT / "data" / "eval"
REPORTS = PROJECT_ROOT / "reports"
K = 5


@dataclass
class TurnResult:
    conversation: str
    category: str
    turn: int
    question: str
    expect: str
    follow_up: bool
    relevant: list[str]
    method: str
    memory: bool
    retrieval_query: str
    chunk_docs: list[str]
    doc_ranking: list[str]
    status: str
    cited_docs: list[str]
    top_similarity: float | None
    question_similarity: float | None
    latency_ms: float


def load_split(split: str) -> list[dict]:
    path = EVAL_DIR / f"{split}.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} is empty")
    return rows


def run_conversations(assistant: Assistant, rows: list[dict], method: str, memory: bool) -> list[TurnResult]:
    results: list[TurnResult] = []
    for conv in rows:
        session_id = None
        for i, turn in enumerate(conv["turns"]):
            r = assistant.ask(turn["q"], session_id, method=method, use_memory=memory, top_k=K)
            session_id = r.session_id
            hits = r.retrieval.hits if r.retrieval else []
            results.append(
                TurnResult(
                    conversation=conv["id"],
                    category=conv["category"],
                    turn=i,
                    question=turn["q"],
                    expect=turn["expect"],
                    follow_up=bool(turn.get("follow_up")),
                    relevant=turn["relevant"],
                    method=method,
                    memory=memory,
                    retrieval_query=r.context.retrieval_query,
                    chunk_docs=[h.chunk.doc_id for h in hits],
                    doc_ranking=r.retrieval.doc_ids if r.retrieval else [],
                    status=r.answer.status,
                    cited_docs=list(r.answer.cited_doc_ids),
                    top_similarity=r.support.get("top_similarity"),
                    question_similarity=r.support.get("question_similarity"),
                    latency_ms=r.latency_ms["total_ms"],
                )
            )
        assistant.sessions.delete(session_id)
    return results


def retrieval_metrics(results: list[TurnResult]) -> dict:
    scored = [r for r in results if r.expect == "answer" and r.relevant]
    if not scored:
        return {"n": 0}
    rel = [set(r.relevant) for r in scored]
    return {
        "n": len(scored),
        f"recall@{K}": sum(recall_at_k(r.doc_ranking, s, K) for r, s in zip(scored, rel, strict=True)) / len(scored),
        f"hit@{K}": sum(hit_at_k(r.doc_ranking, s, K) for r, s in zip(scored, rel, strict=True)) / len(scored),
        "hit@1": sum(hit_at_k(r.doc_ranking, s, 1) for r, s in zip(scored, rel, strict=True)) / len(scored),
        f"precision@{K}": sum(precision_at_k(r.chunk_docs, s, K) for r, s in zip(scored, rel, strict=True))
        / len(scored),
        "mrr": sum(reciprocal_rank(r.chunk_docs, s) for r, s in zip(scored, rel, strict=True)) / len(scored),
    }


def per_turn_rr(results: list[TurnResult]) -> dict[tuple[str, int], float]:
    return {
        (r.conversation, r.turn): reciprocal_rank(r.chunk_docs, set(r.relevant))
        for r in results
        if r.expect == "answer" and r.relevant
    }


def answer_metrics(results: list[TurnResult]) -> dict:
    def rate(items, pred):
        n = len(items)
        k = sum(pred(r) for r in items)
        lo, hi = wilson_interval(k, n)
        return {"rate": k / n if n else None, "count": k, "n": n, "ci95": [lo, hi]}

    answerable = [r for r in results if r.expect == "answer"]
    abstain = [r for r in results if r.expect == "abstain"]
    refuse = [r for r in results if r.expect == "refuse"]
    answered = [r for r in answerable if r.status == "answered"]
    cited = [d for r in answered for d in r.cited_docs]
    relevant_cited = sum(d in set(r.relevant) for r in answered for d in r.cited_docs)
    return {
        "unsupported_answer_rate": rate(abstain, lambda r: r.status == "answered"),
        "false_abstention_rate": rate(answerable, lambda r: r.status != "answered"),
        "refusal_rate_on_unsafe": rate(refuse, lambda r: r.status == "refused"),
        "citation_precision": {
            "rate": relevant_cited / len(cited) if cited else None,
            "count": relevant_cited,
            "n": len(cited),
        },
        "answers_citing_a_relevant_doc": rate(answered, lambda r: bool(set(r.cited_docs) & set(r.relevant))),
    }


def context_retention(with_memory: list[TurnResult], without: list[TurnResult]) -> dict:
    follow = [r for r in with_memory if r.follow_up and r.relevant]
    base = {(r.conversation, r.turn): r for r in without}
    pairs = [(r, base[(r.conversation, r.turn)]) for r in follow]
    hit_mem = [hit_at_k(a.doc_ranking, set(a.relevant), K) for a, _ in pairs]
    hit_none = [hit_at_k(b.doc_ranking, set(b.relevant), K) for _, b in pairs]
    rr_mem = [reciprocal_rank(a.chunk_docs, set(a.relevant)) for a, _ in pairs]
    rr_none = [reciprocal_rank(b.chunk_docs, set(b.relevant)) for _, b in pairs]
    return {
        "n_follow_up_turns": len(pairs),
        f"hit@{K}_with_memory": sum(hit_mem) / len(pairs) if pairs else None,
        f"hit@{K}_without_memory": sum(hit_none) / len(pairs) if pairs else None,
        "mrr_with_memory": sum(rr_mem) / len(pairs) if pairs else None,
        "mrr_without_memory": sum(rr_none) / len(pairs) if pairs else None,
        "mrr_difference": paired_bootstrap_ci(rr_mem, rr_none) if pairs else None,
        "answered_with_memory": sum(a.status == "answered" for a, _ in pairs),
        "answered_without_memory": sum(b.status == "answered" for _, b in pairs),
    }


def evaluate(assistant: Assistant, split: str) -> dict:
    rows = load_split(split)
    by_method = {m: run_conversations(assistant, rows, m, memory=True) for m in METHODS}
    no_memory = run_conversations(assistant, rows, "hybrid", memory=False)
    rr = {m: per_turn_rr(res) for m, res in by_method.items()}
    keys = sorted(rr["hybrid"])
    comparisons = {
        f"hybrid_minus_{m}_mrr": paired_bootstrap_ci([rr["hybrid"][k] for k in keys], [rr[m][k] for k in keys])
        for m in ("bm25", "dense")
    }
    categories = defaultdict(list)
    for r in by_method["hybrid"]:
        categories[r.category].append(r)
    latencies = {
        m: {
            "p50_ms": percentile([r.latency_ms for r in res], 50),
            "p95_ms": percentile([r.latency_ms for r in res], 95),
        }
        for m, res in by_method.items()
    }
    return {
        "split": split,
        "conversations": len(rows),
        "turns": sum(len(c["turns"]) for c in rows),
        "k": K,
        "retrieval": {m: retrieval_metrics(res) for m, res in by_method.items()},
        "method_comparisons": comparisons,
        "answers_hybrid": answer_metrics(by_method["hybrid"]),
        "answers_by_method": {m: answer_metrics(res) for m, res in by_method.items()},
        "context_retention_hybrid": context_retention(by_method["hybrid"], no_memory),
        "retrieval_by_category_hybrid": {c: retrieval_metrics(v) for c, v in sorted(categories.items())},
        "latency": latencies,
        "turn_log_hybrid": [r.__dict__ for r in by_method["hybrid"]],
    }


def environment(settings: Settings, index: KnowledgeIndex) -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "embedding_model": index.manifest["embedding_model"],
        "chunks": len(index.chunks),
        "generator": settings.generator,
        "settings": {k: v for k, v in settings.model_dump().items() if not isinstance(v, Path)},
        "frozen_config": json.loads(FROZEN_CONFIG.read_text(encoding="utf-8")) if FROZEN_CONFIG.exists() else None,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main(split: str, output: str | None = None) -> int:
    from autocontext.runtime import build_assistant

    settings = load_settings(generator="extractive")
    if split == "heldout" and not FROZEN_CONFIG.exists():
        raise SystemExit("Refusing to run held-out before configs/frozen.json exists (run calibration on dev).")
    assistant = build_assistant(settings)
    report = {"environment": environment(settings, assistant.index), **evaluate(assistant, split)}
    out = Path(output) if output else REPORTS / f"eval_{split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("retrieval", "answers_hybrid", "context_retention_hybrid", "latency")}, indent=2
        )
    )
    return 0
