"""Command line: build the index, ask questions, run the retrieval evaluation, serve the API."""

from __future__ import annotations

import argparse
import json
import sys

from autocontext.config import load_settings


def _build_index(args) -> int:
    from autocontext.index.embeddings import SentenceTransformerEmbedder
    from autocontext.index.store import build_index, save_index

    s = load_settings()
    index, report = build_index(
        s.knowledge_base_dir,
        SentenceTransformerEmbedder(s.embedding_model),
        s.max_chunk_words,
        s.chunk_overlap_words,
        s.bm25_k1,
        s.bm25_b,
    )
    save_index(index, s.index_dir)
    print(
        json.dumps(
            {
                "documents": report.documents,
                "chunks": report.chunks,
                "duplicates": report.duplicates,
                "quarantined": report.quarantined,
            },
            indent=2,
        )
    )
    return 0


def _ask(args) -> int:
    from autocontext.runtime import build_assistant

    overrides = {"generator": args.generator} if args.generator else {}
    assistant = build_assistant(load_settings(**overrides))
    session_id = None
    for question in args.questions:
        r = assistant.ask(question, session_id, method=args.method)
        session_id = r.session_id
        print(f"\nQ: {question}")
        if r.context.is_follow_up:
            print(f"   (retrieval query: {r.context.retrieval_query})")
        print(f"A [{r.answer.status}, {r.answer.mode}, confidence {r.answer.confidence}]: {r.answer.text}")
        for src in r.answer.sources:
            print(f"   [{src.number}] {src.title} > {src.section}")
        print(f"   {r.latency_ms['total_ms']:.0f} ms")
    return 0


def _evaluate(args) -> int:
    from autocontext.evaluation.run import main as run_eval

    return run_eval(args.split, args.output)


def _serve(args) -> int:
    import uvicorn

    uvicorn.run("autocontext.api.app:create_default_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autocontext")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build-index", help="parse, chunk, embed and save the knowledge base").set_defaults(fn=_build_index)
    ask = sub.add_parser("ask", help="ask one or more questions in the same session")
    ask.add_argument("questions", nargs="+")
    ask.add_argument("--method", choices=["bm25", "dense", "hybrid"], default="hybrid")
    ask.add_argument("--generator", choices=["extractive", "ollama", "transformers"])
    ask.set_defaults(fn=_ask)
    ev = sub.add_parser("evaluate", help="run the retrieval evaluation on one split")
    ev.add_argument("split", choices=["dev", "heldout"])
    ev.add_argument("--output", default=None)
    ev.set_defaults(fn=_evaluate)
    serve = sub.add_parser("serve", help="run the FastAPI service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(fn=_serve)
    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
